package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/tinfoilsh/inference/sidecar/policy"
)

func TestStagedTinfoilConfigPassesGen2SidecarLaunchAndPolicy(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "tinfoil-config.json"))
	if err != nil {
		t.Fatalf("read tinfoil-config.json: %v", err)
	}
	var cfg struct {
		Containers []struct {
			Command []string            `json:"command"`
			Env     []map[string]string `json:"env"`
		} `json:"containers"`
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatalf("parse tinfoil-config.json: %v", err)
	}
	if len(cfg.Containers) != 1 {
		t.Fatalf("expected 1 container, got %d", len(cfg.Containers))
	}
	container := cfg.Containers[0]
	child := append([]string{"vllm", "serve"}, container.Command...)

	envMap := map[string]string{
		// Set in Dockerfile ENV:
		"PYTHONNOUSERSITE": "1",
		"VLLM_API_KEY":     "synthetic-vllm-key",
		"METRICS_API_KEY":  "synthetic-metrics-key",
	}
	for _, entry := range container.Env {
		for k, v := range entry {
			envMap[k] = v
		}
	}
	envSlice := make([]string, 0, len(envMap))
	for k, v := range envMap {
		envSlice = append(envSlice, k+"="+v)
	}

	if err := policy.CheckLaunch(child, envSlice); err != nil {
		t.Fatalf("staged tinfoil-config.json refused by policy.CheckLaunch: %v", err)
	}
	var wantDP int64 = 4
	for i := 0; i+1 < len(child); i++ {
		if child[i] == "--tensor-parallel-size" && child[i+1] == "4" {
			wantDP = 1
			break
		}
	}
	dpSize, err := policy.DataParallelSize(child)
	if err != nil || dpSize != wantDP {
		t.Fatalf("DataParallelSize = (%d, %v), want (%d, nil)", dpSize, err, wantDP)
	}
	auth, err := selectAuth(func(name string) string { return envMap[name] })
	if err != nil || !auth.enabled {
		t.Fatalf("selectAuth failed: (%+v, %v)", auth, err)
	}
	pol, err := selectPolicy(policy.SettingsFrom(func(name string) string { return envMap[name] }), modelServer{
		model:  servedModelName(child),
		dpSize: dpSize,
	})
	if err != nil || !pol.enabled || pol.countOnly || pol.dpSize != wantDP {
		t.Fatalf("selectPolicy failed: (%+v, %v)", pol, err)
	}
	if pol.admit["/v1/chat/completions"] == nil {
		t.Errorf("policy does not admit /v1/chat/completions")
	}
	for _, blocked := range []string{"/v1/responses", "/tokenize"} {
		if pol.admit[blocked] != nil {
			t.Errorf("policy unexpectedly admits %s", blocked)
		}
	}
}
