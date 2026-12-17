package main

import (
	"context"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

func TestDPRankPolicyValidationStrippingAndAdmissionCapture(t *testing.T) {
	var seenHeader string
	var seenAdmission admission

	inner := withRequestBody(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenHeader = r.Header.Get(dataParallelRankHeader)
		seenAdmission, _ = r.Context().Value(admissionKey{}).(admission)
		w.WriteHeader(http.StatusOK)
	}), nil)

	pol := newRequestPolicy([]string{policy.RouteChatCompletions}, modelServer{dpSize: 4}, defaultTestOptions)
	handler := withRequestPolicy(inner, pol)

	// Valid ranks 0..3: accepted, header stripped before worker, captured into admission.
	for _, rank := range []int64{0, 1, 2, 3} {
		seenHeader = "unset"
		seenAdmission = admission{}
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
			strings.NewReader(chatBody(`,"cache_salt":"u1"`)))
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(dataParallelRankHeader, string(rune('0'+rank)))
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("rank %d: status = %d, want 200 (%s)", rank, rec.Code, rec.Body.String())
		}
		if seenHeader != "" {
			t.Errorf("rank %d: X-Data-Parallel-Rank leaked to worker: %q", rank, seenHeader)
		}
		if !seenAdmission.hasDPRank || seenAdmission.dpRank != rank {
			t.Errorf("rank %d: admission = %+v, want hasDPRank=true dpRank=%d", rank, seenAdmission, rank)
		}
	}

	// Absent header: accepted, hasDPRank=false (lets vLLM load balance across DP ranks).
	seenAdmission = admission{}
	reqAbsent := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(chatBody(`,"cache_salt":"u1"`)))
	reqAbsent.Header.Set("Content-Type", "application/json")
	recAbsent := httptest.NewRecorder()
	handler.ServeHTTP(recAbsent, reqAbsent)
	if recAbsent.Code != http.StatusOK {
		t.Fatalf("absent rank: status = %d, want 200", recAbsent.Code)
	}
	if seenAdmission.hasDPRank {
		t.Errorf("absent rank set hasDPRank=true: %+v", seenAdmission)
	}

	// Invalid headers: rejected 400.
	for name, values := range map[string][]string{
		"negative":       {"-1"},
		"out of range":   {"4"},
		"non integer":    {"two"},
		"empty":          {""},
		"multiple":       {"0", "1"},
	} {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
			strings.NewReader(chatBody(`,"cache_salt":"u1"`)))
		req.Header.Set("Content-Type", "application/json")
		for _, v := range values {
			req.Header.Add(dataParallelRankHeader, v)
		}
		rec := httptest.NewRecorder()
		handler.ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Errorf("%s (%v): status = %d, want 400", name, values, rec.Code)
		}
	}

	// TP-only node (dpSize=1) strips and ignores X-Data-Parallel-Rank (hasDPRank=false).
	seenHeader = "unset"
	seenAdmission = admission{}
	tpOnly := withRequestPolicy(inner, newRequestPolicy([]string{policy.RouteChatCompletions}, modelServer{dpSize: 1}, defaultTestOptions))
	reqTP := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(chatBody(`,"cache_salt":"u1"`)))
	reqTP.Header.Set("Content-Type", "application/json")
	reqTP.Header.Set(dataParallelRankHeader, "0")
	recTP := httptest.NewRecorder()
	tpOnly.ServeHTTP(recTP, reqTP)
	if recTP.Code != http.StatusOK {
		t.Fatalf("TP-only X-Data-Parallel-Rank status = %d, want 200 (stripped)", recTP.Code)
	}
	if seenHeader != "" || seenAdmission.hasDPRank {
		t.Fatalf("TP-only leaked or captured DP rank: header=%q admission=%+v", seenHeader, seenAdmission)
	}
}

func TestGateStampsTrustedDPRankAndRejectsForgedWorkerRank(t *testing.T) {
	dp4Limits := testLimits
	dp4Limits.dataParallelSize = 4

	// 1. Trusted admission stamps fieldDataParallelRank=2 onto the forwarded frame.
	address, frames := fakeEngine(t)
	issued := newAdmissions()
	handoffGate := newGate(address, issued)
	handoffGate.limits.Store(&dp4Limits)
	token, _ := issued.issue(admission{priority: 3, cacheSalt: "salted", hasDPRank: true, dpRank: 2})

	worker, gateSide := net.Pipe()
	defer worker.Close()
	go handoffGate.handle(gateSide)
	go func() {
		_ = writeFrame(worker, frameBind, wholeParts([]byte(token)))
		_ = writeFrame(worker, frameAdd, fixture(t, "text"))
	}()
	select {
	case forwarded := <-frames:
		message, _ := forwarded.parts[0].whole()
		request, err := decodePack(message)
		if err != nil || forwarded.kind != frameAdd {
			t.Fatalf("engine got frame %d (%v)", forwarded.kind, err)
		}
		dpField := request.items[fieldDataParallelRank]
		if dpField.kind != packInt || dpField.integer != 2 {
			t.Fatalf("fieldDataParallelRank = %+v, want int 2", dpField)
		}
		if request.items[fieldPriority].integer != 3 || request.items[fieldCacheSalt].text() != "salted" {
			t.Fatalf("other stamped fields corrupted")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("engine got nothing")
	}

	// 2. Unpinned admission forwards fieldDataParallelRank == nil.
	worker2 := newWorkerRequests()
	worker2.bound = true
	worker2.asked = admission{cacheSalt: "salted", hasDPRank: false}
	forwarded2, err := dp4Limits.admitRequest(fixture(t, "text"), testArrival, worker2)
	if err != nil {
		t.Fatalf("unpinned DP4 request refused: %v", err)
	}
	msg2, _ := forwarded2[0].whole()
	req2, err := decodePack(msg2)
	if err != nil {
		t.Fatal(err)
	}
	if !req2.items[fieldDataParallelRank].isNil() {
		t.Errorf("unpinned DP4 request stamped non-nil rank: %+v", req2.items[fieldDataParallelRank])
	}

	// 3. Compromised worker attempting to set fieldDataParallelRank directly is REFUSED.
	forged := altered(t, "text", func(req *packValue) {
		req.items[fieldDataParallelRank] = packInteger(1)
	})
	worker3 := newWorkerRequests()
	worker3.bound = true
	worker3.asked = admission{hasDPRank: true, dpRank: 1}
	if _, err := dp4Limits.admitRequest(forged, testArrival, worker3); err == nil {
		t.Fatal("compromised worker setting fieldDataParallelRank was NOT refused")
	}

	// 4. Out-of-bounds dpRank in admission fails closed at the gate.
	for _, badRank := range []int64{-1, 4} {
		w := newWorkerRequests()
		w.bound = true
		w.asked = admission{hasDPRank: true, dpRank: badRank}
		if _, err := dp4Limits.admitRequest(fixture(t, "text"), testArrival, w); err == nil {
			t.Errorf("out-of-bounds admission dpRank=%d was NOT refused", badRank)
		}
	}

	// 5. Admission with dpRank on a DP=1 engine fails closed at the gate.
	wTP := newWorkerRequests()
	wTP.bound = true
	wTP.asked = admission{hasDPRank: true, dpRank: 0}
	if _, err := testLimits.admitRequest(fixture(t, "text"), testArrival, wTP); err == nil {
		t.Errorf("dpRank admission on DP=1 engine was NOT refused")
	}
}

func TestAdmissionOfReadsContextDPRank(t *testing.T) {
	ctx := withDPRankChoice(context.Background(), &dpRankChoice{set: true, rank: 3})
	got := admissionOf(ctx, http.Header{priorityHeader: {"4"}}, map[string]any{cacheSaltField: "s"})
	want := admission{priority: 4, cacheSalt: "s", hasDPRank: true, dpRank: 3}
	if got != want {
		t.Fatalf("admissionOf = %+v, want %+v", got, want)
	}
}
