package main

// Fail-closed dual-key bearer authentication at the sidecar boundary.
//
// When SIDECAR_AUTH_MODE=dual-key:
//   - GET/HEAD /health is unauthenticated (container & orchestrator health probes).
//   - /metrics (any folded/case spelling) requires Authorization: Bearer <METRICS_API_KEY>.
//   - All other routes (/v1/*, etc.) require Authorization: Bearer <VLLM_API_KEY>.
//
// Both keys are required to be non-empty and distinct at startup, hashed in
// memory, and stripped from the process environment before spawning the engine
// or worker supervisor so untrusted workers never hold credentials and vLLM's
// fail-open AuthenticationMiddleware never activates. Credential headers are
// stripped from every request immediately after verification.

import (
	"crypto/sha256"
	"crypto/subtle"
	"fmt"
	"net/http"
	"os"
	"strings"
)

const (
	authModeVariable      = "SIDECAR_AUTH_MODE"
	authModeOff           = "off"
	authModeDualKey       = "dual-key"
	vllmAPIKeyVariable    = "VLLM_API_KEY"
	metricsAPIKeyVariable = "METRICS_API_KEY"

	unauthorizedBody = `{"error":"Unauthorized"}`
)

// secretEnvVariables are held only by the sidecar and stripped from all children.
var secretEnvVariables = []string{vllmAPIKeyVariable, metricsAPIKeyVariable}

// authCredentialHeaders are removed immediately after sidecar auth checks so
// neither the engine nor untrusted request workers ever see caller credentials.
var authCredentialHeaders = []string{
	"Authorization",
	"Cookie",
	"Proxy-Authorization",
	"X-Api-Key",
}

type bearerAuth struct {
	enabled        bool
	hasKeys        bool
	vllmKeyHash    [sha256.Size]byte
	metricsKeyHash [sha256.Size]byte
}

func (a bearerAuth) String() string {
	if !a.enabled {
		return authModeOff
	}
	return authModeDualKey
}

// selectAuth parses SIDECAR_AUTH_MODE and hashes required bearer keys fail-closed.
func selectAuth(lookup func(string) string) (bearerAuth, error) {
	mode := strings.TrimSpace(lookup(authModeVariable))
	vllmKey := lookup(vllmAPIKeyVariable)
	metricsKey := lookup(metricsAPIKeyVariable)
	switch mode {
	case "", authModeOff:
		if vllmKey != "" || metricsKey != "" {
			return bearerAuth{}, fmt.Errorf(
				"%s is %q while %s or %s is set; set %s=%s to enforce fail-closed dual-key auth",
				authModeVariable, mode, vllmAPIKeyVariable, metricsAPIKeyVariable, authModeVariable, authModeDualKey,
			)
		}
		return bearerAuth{}, nil
	case authModeDualKey:
		if strings.TrimSpace(vllmKey) == "" {
			return bearerAuth{}, fmt.Errorf("%s=%s requires non-empty %s", authModeVariable, authModeDualKey, vllmAPIKeyVariable)
		}
		if strings.TrimSpace(metricsKey) == "" {
			return bearerAuth{}, fmt.Errorf("%s=%s requires non-empty %s", authModeVariable, authModeDualKey, metricsAPIKeyVariable)
		}
		if vllmKey == metricsKey {
			return bearerAuth{}, fmt.Errorf("%s and %s must be distinct", vllmAPIKeyVariable, metricsAPIKeyVariable)
		}
		return bearerAuth{
			enabled:        true,
			hasKeys:        true,
			vllmKeyHash:    sha256.Sum256([]byte(vllmKey)),
			metricsKeyHash: sha256.Sum256([]byte(metricsKey)),
		}, nil
	default:
		return bearerAuth{}, fmt.Errorf("%s: unknown auth mode %q", authModeVariable, mode)
	}
}

// unsetSecretEnv removes API keys from the sidecar's own environment.
func unsetSecretEnv() {
	for _, name := range secretEnvVariables {
		_ = os.Unsetenv(name)
	}
}

// stripSecretEnv returns a copy of environment without API key variables.
func stripSecretEnv(environment []string) []string {
	filtered := make([]string, 0, len(environment))
	for _, entry := range environment {
		name, _, _ := strings.Cut(entry, "=")
		secret := false
		for _, blocked := range secretEnvVariables {
			if name == blocked {
				secret = true
				break
			}
		}
		if !secret {
			filtered = append(filtered, entry)
		}
	}
	return filtered
}

// foldPath collapses repeated slashes and lowercases a path for prefix guards.
func foldPath(rawPath string) string {
	var parts []string
	for part := range strings.SplitSeq(rawPath, "/") {
		if part != "" {
			parts = append(parts, strings.ToLower(part))
		}
	}
	return "/" + strings.Join(parts, "/")
}

// hasDotSegment reports whether rawPath contains any "." or ".." path segment.
func hasDotSegment(rawPath string) bool {
	for part := range strings.SplitSeq(rawPath, "/") {
		if part == "." || part == ".." {
			return true
		}
	}
	return false
}

// isMetricsGuarded reports whether rawPath targets /metrics in any slash or case
// spelling on an exact path-segment boundary.
func isMetricsGuarded(rawPath string) bool {
	folded := foldPath(rawPath)
	return folded == metricsPath || strings.HasPrefix(folded, metricsPath+"/")
}

// authorizedBearer checks for a single Authorization: Bearer <token> matching wantHash.
func authorizedBearer(header http.Header, wantHash [sha256.Size]byte) bool {
	values := header.Values(authorizationHeader)
	if len(values) != 1 {
		return false
	}
	scheme, token, ok := strings.Cut(values[0], " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") || token == "" {
		return false
	}
	gotHash := sha256.Sum256([]byte(token))
	return subtle.ConstantTimeCompare(gotHash[:], wantHash[:]) == 1
}

func stripAuthCredentials(header http.Header) {
	for _, name := range authCredentialHeaders {
		header.Del(name)
	}
}

func writeUnauthorized(writer http.ResponseWriter) {
	writer.Header().Set("Content-Type", "application/json")
	writer.Header().Set("WWW-Authenticate", "Bearer")
	writer.WriteHeader(http.StatusUnauthorized)
	_, _ = writer.Write([]byte(unauthorizedBody))
}

// withBearerAuth enforces fail-closed dual-key bearer auth in front of next.
func withBearerAuth(next http.Handler, auth bearerAuth) http.Handler {
	if !auth.enabled {
		return next
	}
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		// Reject any dot-segment traversal path fail-closed before route or key dispatch
		// so neither VLLM_API_KEY nor METRICS_API_KEY can cross key boundaries.
		if hasDotSegment(request.URL.Path) || (request.URL.RawPath != "" && hasDotSegment(request.URL.RawPath)) {
			writeUnauthorized(writer)
			return
		}
		isHealthRead := (request.Method == http.MethodGet || request.Method == http.MethodHead) &&
			request.URL.Path == healthPath
		if isHealthRead {
			stripAuthCredentials(request.Header)
			next.ServeHTTP(writer, request)
			return
		}
		if !auth.hasKeys {
			writeUnauthorized(writer)
			return
		}
		want := auth.vllmKeyHash
		if isMetricsGuarded(request.URL.Path) {
			want = auth.metricsKeyHash
		}
		if !authorizedBearer(request.Header, want) {
			writeUnauthorized(writer)
			return
		}
		stripAuthCredentials(request.Header)
		next.ServeHTTP(writer, request)
	})
}
