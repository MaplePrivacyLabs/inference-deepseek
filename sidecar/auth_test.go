package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

func TestSelectAuthFailClosed(t *testing.T) {
	lookup := func(env map[string]string) func(string) string {
		return func(key string) string { return env[key] }
	}

	if auth, err := selectAuth(lookup(nil)); err != nil || auth.enabled {
		t.Fatalf("unset auth mode: got (%+v, %v), want disabled", auth, err)
	}
	if auth, err := selectAuth(lookup(map[string]string{authModeVariable: "off"})); err != nil || auth.enabled {
		t.Fatalf("off auth mode: got (%+v, %v), want disabled", auth, err)
	}

	valid := map[string]string{
		authModeVariable:      authModeDualKey,
		vllmAPIKeyVariable:    "test-vllm-secret",
		metricsAPIKeyVariable: "test-metrics-secret",
	}
	auth, err := selectAuth(lookup(valid))
	if err != nil || !auth.enabled || !auth.hasKeys {
		t.Fatalf("valid dual-key auth refused: (%+v, %v)", auth, err)
	}

	invalid := map[string]map[string]string{
		"unknown mode":                     {authModeVariable: "single-key"},
		"unset mode with vllm key":         {vllmAPIKeyVariable: "v"},
		"unset mode with metrics key":      {metricsAPIKeyVariable: "m"},
		"off mode with vllm key":           {authModeVariable: authModeOff, vllmAPIKeyVariable: "v"},
		"off mode with metrics key":        {authModeVariable: authModeOff, metricsAPIKeyVariable: "m"},
		"off mode with both keys":          {authModeVariable: authModeOff, vllmAPIKeyVariable: "v", metricsAPIKeyVariable: "m"},
		"missing vllm key":                 {authModeVariable: authModeDualKey, metricsAPIKeyVariable: "m"},
		"whitespace vllm key":              {authModeVariable: authModeDualKey, vllmAPIKeyVariable: "   ", metricsAPIKeyVariable: "m"},
		"missing metrics key":              {authModeVariable: authModeDualKey, vllmAPIKeyVariable: "v"},
		"whitespace metrics key":           {authModeVariable: authModeDualKey, vllmAPIKeyVariable: "v", metricsAPIKeyVariable: "\t"},
		"identical keys rejected":          {authModeVariable: authModeDualKey, vllmAPIKeyVariable: "same", metricsAPIKeyVariable: "same"},
	}
	for name, env := range invalid {
		if _, err := selectAuth(lookup(env)); err == nil {
			t.Errorf("%s: unexpectedly accepted", name)
		}
	}
}

func TestStripSecretEnv(t *testing.T) {
	input := []string{
		"PATH=/usr/bin",
		"VLLM_API_KEY=secret-v",
		"VLLM_NO_USAGE_STATS=1",
		"METRICS_API_KEY=secret-m",
		"VLLM_API_KEY_OTHER=keep-me",
	}
	got := stripSecretEnv(input)
	want := []string{"PATH=/usr/bin", "VLLM_NO_USAGE_STATS=1", "VLLM_API_KEY_OTHER=keep-me"}
	if !slices.Equal(got, want) {
		t.Fatalf("stripSecretEnv = %v, want %v", got, want)
	}
}

func TestWithBearerAuthDualKeyMatrixAndHeaderStripping(t *testing.T) {
	const (
		vllmKey    = "maple-test-vllm-key"
		metricsKey = "maple-test-metrics-key"
	)
	auth, err := selectAuth(func(name string) string {
		switch name {
		case authModeVariable:
			return authModeDualKey
		case vllmAPIKeyVariable:
			return vllmKey
		case metricsAPIKeyVariable:
			return metricsKey
		}
		return ""
	})
	if err != nil {
		t.Fatal(err)
	}

	var seenHeaders http.Header
	upstream := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		seenHeaders = r.Header.Clone()
		w.WriteHeader(http.StatusOK)
	})
	handler := withBearerAuth(upstream, auth)

	cases := []struct {
		name       string
		method     string
		path       string
		authHeader []string
		wantStatus int
	}{
		{"health GET unauthenticated", http.MethodGet, "/health", nil, http.StatusOK},
		{"health HEAD unauthenticated", http.MethodHead, "/health", nil, http.StatusOK},
		{"health dot-segment rejected", http.MethodGet, "/./health", nil, http.StatusUnauthorized},
		{"health POST requires vllm key", http.MethodPost, "/health", nil, http.StatusUnauthorized},
		{"metrics no auth", http.MethodGet, "/metrics", nil, http.StatusUnauthorized},
		{"metrics wrong key", http.MethodGet, "/metrics", []string{"Bearer wrong"}, http.StatusUnauthorized},
		{"metrics rejects vllm key", http.MethodGet, "/metrics", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics double slash rejects vllm key", http.MethodGet, "//metrics", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics uppercase rejects vllm key", http.MethodGet, "/METRICS", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics subpath rejects vllm key", http.MethodGet, "/metrics/extra", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics segment boundary rejects metrics key on /metrics_other", http.MethodGet, "/metrics_other", []string{"Bearer " + metricsKey}, http.StatusUnauthorized},
		{"metrics dot-segment rejects vllm key", http.MethodGet, "/./metrics", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics dot-segment rejects metrics key", http.MethodGet, "/./metrics", []string{"Bearer " + metricsKey}, http.StatusUnauthorized},
		{"metrics parent-traversal rejects vllm key", http.MethodGet, "/v1/../metrics", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics parent-traversal rejects metrics key", http.MethodGet, "/v1/../metrics", []string{"Bearer " + metricsKey}, http.StatusUnauthorized},
		{"metrics mixed-case traversal rejects vllm key", http.MethodGet, "/a/../METRICS/extra", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics mixed-case traversal rejects metrics key", http.MethodGet, "/a/../METRICS/extra", []string{"Bearer " + metricsKey}, http.StatusUnauthorized},
		{"metrics root-climb rejects vllm key", http.MethodGet, "/../metrics", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics root-climb rejects metrics key", http.MethodGet, "/../metrics", []string{"Bearer " + metricsKey}, http.StatusUnauthorized},
		{"metrics climb-out to models rejects vllm key", http.MethodGet, "/metrics/../v1/models", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics climb-out to models rejects metrics key", http.MethodGet, "/metrics/../v1/models", []string{"Bearer " + metricsKey}, http.StatusUnauthorized},
		{"metrics climb-out to chat rejects vllm key", http.MethodPost, "/metrics/../v1/chat/completions", []string{"Bearer " + vllmKey}, http.StatusUnauthorized},
		{"metrics climb-out to chat rejects metrics key", http.MethodPost, "/metrics/../v1/chat/completions", []string{"Bearer " + metricsKey}, http.StatusUnauthorized},
		{"metrics accepts metrics key", http.MethodGet, "/metrics", []string{"Bearer " + metricsKey}, http.StatusOK},
		{"metrics accepts lowercase bearer scheme", http.MethodGet, "/metrics", []string{"bearer " + metricsKey}, http.StatusOK},
		{"metrics rejects duplicate auth header", http.MethodGet, "/metrics", []string{"Bearer " + metricsKey, "Bearer other"}, http.StatusUnauthorized},
		{"models no auth", http.MethodGet, "/v1/models", nil, http.StatusUnauthorized},
		{"models rejects metrics key", http.MethodGet, "/v1/models", []string{"Bearer " + metricsKey}, http.StatusUnauthorized},
		{"models accepts vllm key", http.MethodGet, "/v1/models", []string{"Bearer " + vllmKey}, http.StatusOK},
		{"chat no auth", http.MethodPost, "/v1/chat/completions", nil, http.StatusUnauthorized},
		{"chat rejects metrics key", http.MethodPost, "/v1/chat/completions", []string{"Bearer " + metricsKey}, http.StatusUnauthorized},
		{"chat accepts vllm key", http.MethodPost, "/v1/chat/completions", []string{"Bearer " + vllmKey}, http.StatusOK},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			seenHeaders = nil
			req := httptest.NewRequest(tc.method, tc.path, nil)
			for _, h := range tc.authHeader {
				req.Header.Add("Authorization", h)
			}
			req.Header.Set("Proxy-Authorization", "Basic leak")
			req.Header.Set("X-Api-Key", "leak")
			req.Header.Set("Cookie", "session=leak")
			req.Header.Set("X-Safe-Keep", "kept")

			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)
			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d, want %d (body=%q)", rec.Code, tc.wantStatus, rec.Body.String())
			}
			if tc.wantStatus == http.StatusUnauthorized {
				if rec.Header().Get("WWW-Authenticate") != "Bearer" {
					t.Errorf("missing WWW-Authenticate: Bearer header")
				}
				if seenHeaders != nil {
					t.Errorf("unauthenticated request reached upstream")
				}
				return
			}
			for _, blocked := range authCredentialHeaders {
				if got := seenHeaders.Get(blocked); got != "" {
					t.Errorf("credential header %s leaked upstream: %q", blocked, got)
				}
			}
			if seenHeaders.Get("X-Safe-Keep") != "kept" {
				t.Errorf("non-credential header dropped")
			}
		})
	}
}

func TestWithBearerAuthFailsClosedWithoutKeys(t *testing.T) {
	handler := withBearerAuth(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Fatal("handler reached without keys")
	}), bearerAuth{enabled: true, hasKeys: false})

	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer anything")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("status = %d, want 401", rec.Code)
	}
}

func TestDualKeyAuthAndStrictChatCompletionsPolicy(t *testing.T) {
	const (
		vllmKey    = "maple-vllm-key"
		metricsKey = "maple-metrics-key"
	)
	auth, err := selectAuth(func(name string) string {
		switch name {
		case authModeVariable:
			return authModeDualKey
		case vllmAPIKeyVariable:
			return vllmKey
		case metricsAPIKeyVariable:
			return metricsKey
		}
		return ""
	})
	if err != nil {
		t.Fatal(err)
	}

	var forwardedBody string
	var forwardedHeaders http.Header
	backend := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		forwardedBody = string(raw)
		forwardedHeaders = r.Header.Clone()
		w.WriteHeader(http.StatusOK)
	})

	pol := newRequestPolicy([]string{policy.RouteChatCompletions}, modelServer{dpSize: 4}, defaultTestOptions)
	handler := withBearerAuth(withRequestPolicy(backend, pol), auth)

	// 1. Valid VLLM_API_KEY + per-user cache_salt -> 200, salt HMAC-rewritten, Authorization stripped.
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(chatBody(`,"cache_salt":"user-a-salt"`)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+vllmKey)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("salted chat status = %d, want 200 (%s)", rec.Code, rec.Body.String())
	}
	if forwardedHeaders.Get("Authorization") != "" {
		t.Errorf("Authorization reached backend")
	}
	if !strings.Contains(forwardedBody, `"cache_salt":"`) || strings.Contains(forwardedBody, "user-a-salt") {
		t.Errorf("cache_salt was not HMAC-rewritten: %s", forwardedBody)
	}

	// 2. Valid VLLM_API_KEY WITHOUT cache_salt -> 401 fail-closed (no cross-tenant KV bucket collapse).
	reqNoSalt := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(chatBody("")))
	reqNoSalt.Header.Set("Content-Type", "application/json")
	reqNoSalt.Header.Set("Authorization", "Bearer "+vllmKey)
	recNoSalt := httptest.NewRecorder()
	handler.ServeHTTP(recNoSalt, reqNoSalt)
	if recNoSalt.Code != http.StatusUnauthorized {
		t.Fatalf("unsalted chat status = %d, want 401 fail-closed (%s)", recNoSalt.Code, recNoSalt.Body.String())
	}

	// 3. /v1/responses and /tokenize are blocked (404) under chat-completions route.
	for _, blocked := range []string{"/v1/responses", "/tokenize"} {
		r := httptest.NewRequest(http.MethodPost, blocked, strings.NewReader(`{"model":"m"}`))
		r.Header.Set("Content-Type", "application/json")
		r.Header.Set("Authorization", "Bearer "+vllmKey)
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, r)
		if w.Code != http.StatusNotFound {
			t.Errorf("%s status = %d, want 404", blocked, w.Code)
		}
	}
}
