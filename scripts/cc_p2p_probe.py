"""Wave 0 Blackwell Confidential Compute 4-GPU P2P & specialized-decode micro-probe.

Coordinator mode (default):
  - Immediately binds 0.0.0.0:8001 serving:
      GET /health  -> 200 ok
      GET /metrics -> JSON diagnostic report gated by constant-time
                      Authorization: Bearer $METRICS_API_KEY
  - Strips VLLM_API_KEY and METRICS_API_KEY before spawning a 4-GPU torchrun
    worker (`--worker`) that probes CUDA P2P access, symm_mem vs CUDA IPC,
    AllReduceMHC (1-shot LL vs 2-shot BT), LamportAllGather,
    DSparkShardedMarkovSampler, and PublishingMxfp8Linear under Blackwell CC.
"""

from __future__ import annotations

import hmac
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPORT_PATH = Path("/tmp/cc_p2p_report.json")
WORKER_LOG_PATH = Path("/tmp/cc_p2p_worker.log")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _run_coordinator() -> None:
    metrics_key = os.environ.get("METRICS_API_KEY", "")
    if not metrics_key:
        print("cc_p2p_probe: METRICS_API_KEY missing; refusing to start", file=sys.stderr, flush=True)
        sys.exit(2)

    state: dict[str, Any] = {
        "status": "starting",
        "started_at": time.time(),
        "pid": os.getpid(),
    }
    _write_json_atomic(REPORT_PATH, state)

    child_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("VLLM_API_KEY", "METRICS_API_KEY")
    }
    child_env.setdefault("VLLM_DSV41_UNICAST_P2P_MHC", "1")
    child_env.setdefault("VLLM_CACHE_ROOT", "/tmp/vllm-cache")
    child_env.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
    child_env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor")
    child_env.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/torch-extensions")
    child_env.setdefault("FLASHINFER_WORKSPACE_BASE", "/tmp/flashinfer")
    child_env.setdefault("NUMBA_CACHE_DIR", "/tmp/numba")
    child_env.setdefault("DG_JIT_CACHE_DIR", "/tmp/deep_gemm")
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    for key in (
        "VLLM_CACHE_ROOT",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "FLASHINFER_WORKSPACE_BASE",
        "NUMBA_CACHE_DIR",
        "DG_JIT_CACHE_DIR",
    ):
        Path(child_env[key]).mkdir(parents=True, exist_ok=True)

    def _run_worker() -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            "--master_addr=127.0.0.1",
            "--master_port=29517",
            "/opt/tinfoil/cc_p2p_probe.py",
            "--worker",
        ]
        t0 = time.time()
        _write_json_atomic(
            REPORT_PATH,
            {"status": "running", "started_at": t0, "cmd": cmd},
        )
        try:
            with WORKER_LOG_PATH.open("w", encoding="utf-8") as logf:
                proc = subprocess.run(
                    cmd,
                    env=child_env,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    timeout=600,
                    check=False,
                )
            rc = proc.returncode
            try:
                cur = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            except Exception:
                cur = {}
            if cur.get("status") != "done":
                cur["status"] = "failed" if rc != 0 else "done_no_report"
            cur["worker_returncode"] = rc
            cur["elapsed_s"] = round(time.time() - t0, 3)
            _write_json_atomic(REPORT_PATH, cur)
        except Exception as exc:
            _write_json_atomic(
                REPORT_PATH,
                {
                    "status": "coordinator_error",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "elapsed_s": round(time.time() - t0, 3),
                },
            )

    threading.Thread(target=_run_worker, daemon=True).start()

    expected_auth = f"Bearer {metrics_key}".encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D401
            pass

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                body = b"ok\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/metrics":
                auth = self.headers.get("Authorization", "").encode("utf-8")
                if not hmac.compare_digest(auth, expected_auth):
                    body = b'{"error":"unauthorized"}\n'
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                try:
                    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
                except Exception as exc:
                    report = {"status": "read_error", "error": repr(exc)}

                if WORKER_LOG_PATH.is_file():
                    raw_log = WORKER_LOG_PATH.read_text(encoding="utf-8", errors="replace")
                    report["worker_log_tail"] = raw_log[-12000:]

                body = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            body = b'{"error":"not_found"}\n'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("0.0.0.0", 8001), Handler)
    print("cc_p2p_probe: HTTP server listening on 0.0.0.0:8001", flush=True)
    server.serve_forever()


def _bench_cuda_events(fn, *, warmup: int = 30, iters: int = 200, use_graph: bool = True) -> dict[str, float]:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    if use_graph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.cuda.synchronize()
        run_fn = g.replay
        for _ in range(10):
            run_fn()
        torch.cuda.synchronize()
    else:
        run_fn = fn

    times_us: list[float] = []
    # Measure batched chunks of 10 replays to amortize event launch overhead
    batch = 10
    n_chunks = max(5, iters // batch)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_chunks)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_chunks)]
    for i in range(n_chunks):
        starts[i].record()
        for _ in range(batch):
            run_fn()
        ends[i].record()
    torch.cuda.synchronize()
    for s, e in zip(starts, ends):
        times_us.append((s.elapsed_time(e) * 1000.0) / batch)
    times_us.sort()
    mid = len(times_us) // 2
    p90 = times_us[min(len(times_us) - 1, int(len(times_us) * 0.9))]
    return {
        "median_us": round(times_us[mid], 3),
        "min_us": round(times_us[0], 3),
        "p90_us": round(p90, 3),
    }


def _run_worker_main() -> None:
    import ctypes
    import importlib.metadata

    import torch
    import torch.distributed as dist

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    report: dict[str, Any] = {
        "status": "running",
        "world_size": world_size,
        "env": {
            k: os.environ.get(k)
            for k in (
                "VLLM_CONFIDENTIAL_COMPUTE",
                "VLLM_DISABLE_UVA",
                "NCCL_NVLS_ENABLE",
                "VLLM_DSV41_UNICAST_P2P_MHC",
                "VLLM_DSV41_P2P_BACKEND",
            )
        },
        "versions": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "tests": {},
    }
    for pkg in ("vllm", "flashinfer-python", "triton", "nvidia-cutlass-dsl"):
        try:
            report["versions"][pkg] = importlib.metadata.version(pkg)
        except Exception:
            report["versions"][pkg] = None

    # 1. Initialize vLLM distributed TP=4
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )

    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method="env://",
        local_rank=local_rank,
        backend="nccl",
    )
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=world_size)
    tp = get_tp_group()

    # 2. Device & P2P probe
    from vllm.models.deepseek_v41.nvidia.ops.cute_dsl import p2p_peer

    dev_name = torch.cuda.get_device_name(local_rank)
    cap = torch.cuda.get_device_capability(local_rank)
    rt = p2p_peer._cudart()
    can_row: list[int] = []
    for peer in range(world_size):
        if peer == local_rank:
            can_row.append(1)
        else:
            c = ctypes.c_int(0)
            rc = rt.cudaDeviceCanAccessPeer(ctypes.byref(c), local_rank, peer)
            can_row.append(int(c.value) if rc == 0 else -rc)
    enable_row = p2p_peer.enable_peer_access(local_rank, world_size)

    gathered_dev: list[Any] = [None] * world_size
    dist.all_gather_object(
        gathered_dev,
        {
            "rank": rank,
            "device": dev_name,
            "capability": list(cap),
            "can_access_peer": can_row,
            "enable_peer_access": enable_row,
        },
        group=tp.cpu_group,
    )
    report["devices"] = gathered_dev

    def _run_step(name: str, fn) -> None:
        dist.barrier(group=tp.cpu_group)
        try:
            res = fn()
            err = None
        except Exception as exc:
            res = None
            err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        all_res: list[Any] = [None] * world_size
        all_err: list[Any] = [None] * world_size
        dist.all_gather_object(all_res, res, group=tp.cpu_group)
        dist.all_gather_object(all_err, err, group=tp.cpu_group)
        if rank == 0:
            if any(all_err):
                report["tests"][name] = {"ok": False, "errors": all_err}
            else:
                report["tests"][name] = {"ok": True, "rank0": all_res[0]}
            _write_json_atomic(REPORT_PATH, report)

    # 3. Peer allocation probe: test every backend individually + auto fallback!
    def _test_alloc():
        out: dict[str, Any] = {}
        for mode in ("symm_mem", "cuda_ipc", "cuda_vmm_fabric", "cuda_vmm_fd", "auto"):
            dist.barrier(group=tp.cpu_group)
            try:
                if mode == "auto":
                    os.environ.pop("VLLM_DSV41_P2P_BACKEND", None)
                else:
                    os.environ["VLLM_DSV41_P2P_BACKEND"] = mode
                alloc = p2p_peer.allocate_peer_buffer(
                    (1024,), torch.bfloat16, device, tp.device_group, cpu_group=tp.cpu_group
                )
                out[mode] = {
                    "ok": True,
                    "backend": alloc.backend,
                    "multicast_ptr": hex(alloc.multicast_ptr),
                    "peer_ptrs": [hex(p) for p in alloc.peer_ptrs],
                }
            except Exception as exc:
                out[mode] = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            finally:
                os.environ.pop("VLLM_DSV41_P2P_BACKEND", None)
        out["last_backend_errors"] = dict(p2p_peer.LAST_BACKEND_ERRORS)
        return out

    _run_step("peer_allocation", _test_alloc)

    # 4. NCCL baseline all-reduce latency at M=6, 24, 48, 64 (H=5120 BF16)
    def _test_nccl():
        out = {}
        for m in (6, 24, 48, 64):
            x = torch.randn(m, 5120, dtype=torch.bfloat16, device=device)

            def _op():
                dist.all_reduce(x, group=tp.device_group)

            out[f"M={m}"] = _bench_cuda_events(_op, warmup=20, iters=100, use_graph=True)
        return out

    _run_step("nccl_all_reduce", _test_nccl)

    # 5. AllReduceMHC correctness + 1-shot LL vs 2-shot BT latency
    def _test_all_reduce_mhc():
        from vllm.models.deepseek_v41.nvidia.ops.cute_dsl import AllReduceMHC

        hidden, hc, top_k = 5120, 4, 8
        os.environ["VLLM_DSV41_BT_MIN_ROWS"] = "64"
        os.environ["VLLM_DSV41_BT_MIN_FINALIZE_ROWS"] = "64"
        ar_ll = AllReduceMHC(
            hidden_size=hidden,
            hc_mult=hc,
            max_num_tokens=128,
            top_k=top_k,
            device=device,
            quantize_layer_input=True,
            residual_only=True,
        )
        os.environ["VLLM_DSV41_BT_MIN_ROWS"] = "4"
        os.environ["VLLM_DSV41_BT_MIN_FINALIZE_ROWS"] = "4"
        ar_bt = AllReduceMHC(
            hidden_size=hidden,
            hc_mult=hc,
            max_num_tokens=128,
            top_k=top_k,
            device=device,
            quantize_layer_input=True,
            residual_only=True,
        )
        os.environ["VLLM_DSV41_BT_MIN_ROWS"] = "64"
        os.environ["VLLM_DSV41_BT_MIN_FINALIZE_ROWS"] = "64"

        res: dict[str, Any] = {
            "use_unicast": ar_ll._use_unicast,
            "multicast_ptr": hex(ar_ll._multicast),
            "correctness": {},
            "latency_ll": {},
            "latency_bt": {},
        }
        torch.manual_seed(1234 + rank)
        for m in (6, 24, 48, 64):
            x = torch.randn(m, hidden, dtype=torch.bfloat16, device=device) * 0.25
            torch.manual_seed(999)
            residual = torch.randn(m, hc, hidden, dtype=torch.bfloat16, device=device) * 0.25
            post = torch.randn(m, hc, dtype=torch.float32, device=device) * 0.25
            comb = torch.randn(m, hc, hc, dtype=torch.float32, device=device) * 0.25
            pre = torch.randn(m, hc, dtype=torch.float32, device=device) * 0.25
            gamma = torch.ones(hidden, dtype=torch.bfloat16, device=device)

            # Reference sum via NCCL
            x_sum = x.clone()
            dist.all_reduce(x_sum, group=tp.device_group)
            ref_res = torch.einsum("mij,mih->mjh", comb, residual.float()) + post.unsqueeze(-1) * x_sum.float().unsqueeze(1)
            ref_col = torch.einsum("mi,mih->mh", pre, ref_res)
            rms = torch.rsqrt(ref_col.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            ref_norm = (ref_col * rms * gamma.float()).to(torch.bfloat16)

            out_res_ll, out_norm_ll = ar_ll(x, residual.clone(), post, comb, pre, gamma, 1e-6)
            out_res_bt, out_norm_bt = ar_bt(x, residual.clone(), post, comb, pre, gamma, 1e-6)
            torch.cuda.synchronize()
            err_ll = (out_norm_ll.float() - ref_norm.float()).abs().max().item()
            err_bt = (out_norm_bt.float() - ref_norm.float()).abs().max().item()
            err_ll_bt = (out_norm_ll.float() - out_norm_bt.float()).abs().max().item()
            res["correctness"][f"M={m}"] = {
                "ll_vs_ref_max_abs": round(err_ll, 6),
                "bt_vs_ref_max_abs": round(err_bt, 6),
                "ll_vs_bt_max_abs": round(err_ll_bt, 6),
            }

            if m < 64:
                res["latency_ll"][f"M={m}"] = _bench_cuda_events(
                    lambda: ar_ll(x, residual, post, comb, pre, gamma, 1e-6),
                    warmup=20,
                    iters=100,
                    use_graph=True,
                )
            res["latency_bt"][f"M={m}"] = _bench_cuda_events(
                lambda: ar_bt(x, residual, post, comb, pre, gamma, 1e-6),
                warmup=20,
                iters=100,
                use_graph=True,
            )
        return res

    _run_step("all_reduce_mhc", _test_all_reduce_mhc)

    # 6. LamportAllGather correctness + latency vs NCCL
    def _test_all_gather():
        from vllm.models.deepseek_v41.nvidia.ops.cute_dsl import LamportAllGather

        ag = LamportAllGather(rank_capacity_bytes=4 * 1024 * 1024, device=device)
        out: dict[str, Any] = {"use_unicast": ag._use_unicast, "shapes": {}}
        for m, cols in ((6, 39296), (24, 39296)):
            inp = torch.randn(m, cols, dtype=torch.bfloat16, device=device)
            ref = torch.empty(world_size * m, cols, dtype=torch.bfloat16, device=device)
            dist.all_gather_into_tensor(ref, inp, group=tp.device_group)
            got = ag(inp)
            torch.cuda.synchronize()
            max_err = (got.float() - ref.float()).abs().max().item()
            t_lamport = _bench_cuda_events(lambda: ag(inp), warmup=20, iters=100, use_graph=True)
            t_nccl = _bench_cuda_events(
                lambda: dist.all_gather_into_tensor(ref, inp, group=tp.device_group),
                warmup=20,
                iters=100,
                use_graph=True,
            )
            out["shapes"][f"{m}x{cols}"] = {
                "max_abs_err": round(max_err, 6),
                "lamport_us": t_lamport,
                "nccl_us": t_nccl,
            }
        return out

    _run_step("lamport_all_gather", _test_all_gather)

    # 7. DSparkShardedMarkovSampler allocation + run + latency
    def _test_sharded_markov():
        from vllm.models.deepseek_v41.nvidia.specialized_decode.sampling.sharded_markov import (
            DSparkShardedMarkovSampler,
        )

        vocab = 129280  # exact DeepSeek-V4.1-Flash-1214 vocab (divisible by 64, <= 131071)
        steps = 5
        torch.manual_seed(42)
        embed = torch.randn(vocab, 256, dtype=torch.bfloat16, device=device) * 0.1
        head = torch.randn(vocab, 256, dtype=torch.bfloat16, device=device) * 0.1
        sampler = DSparkShardedMarkovSampler(
            embed_weight=embed,
            head_weight=head,
            vocab_size=vocab,
            num_steps=steps,
            cache_dtype=torch.bfloat16,
            group=tp.cpu_group,
            max_num_reqs=8,
            timeout_ms=5000,
        )
        out: dict[str, Any] = {"max_rows": sampler.max_rows, "latency": {}}
        for rows in (1, 4, 8):
            base_logits = torch.randn(
                rows, steps, vocab // world_size, dtype=torch.bfloat16, device=device
            )
            input_ids = torch.randint(0, vocab, (rows,), dtype=torch.int32, device=device)
            idx_mapping = torch.arange(rows * steps, dtype=torch.int64, device=device)
            sample_pos = torch.zeros(rows * steps, dtype=torch.int64, device=device)
            seeds = torch.full((rows * steps,), 123, dtype=torch.int64, device=device)
            temperature = torch.ones(rows, dtype=torch.float32, device=device)
            logits_cache = torch.empty(rows * steps, vocab, dtype=torch.bfloat16, device=device)
            draft_tokens = torch.empty(rows, steps, dtype=torch.int64, device=device)

            def _op():
                sampler.fork_noise(idx_mapping, sample_pos, seeds)
                sampler.join_noise()
                sampler.sample(
                    base_logits,
                    input_ids,
                    1,
                    idx_mapping,
                    temperature,
                    logits_cache,
                    draft_tokens,
                )

            out["latency"][f"B={rows}"] = _bench_cuda_events(
                _op, warmup=10, iters=50, use_graph=True
            )
        return out

    _run_step("sharded_markov", _test_sharded_markov)

    # 8. Check PublishingMxfp8Linear JIT compile with unicast peer addresses
    def _test_publishing_gemm():
        from types import SimpleNamespace

        from vllm.models.deepseek_v41.nvidia.specialized_decode.boundary.all_reduce import (
            BoundaryAllReduce,
        )
        from vllm.models.deepseek_v41.nvidia.specialized_decode.boundary.publishing_gemm import (
            PublishingMxfp8Linear,
        )

        cfg = SimpleNamespace(hidden_size=5120, hc_mult=4, num_experts_per_tok=8)
        bar = BoundaryAllReduce(cfg, quantize_layer_input=True)
        pub = PublishingMxfp8Linear(bar)
        compiled = pub._compile((128, 4, 1, 1), device)
        return {
            "compiled": compiled is not None,
            "multicast": hex(bar.publish_target()[0]),
            "peers_len": len(bar.publish_peers()),
        }

    _run_step("publishing_gemm_init", _test_publishing_gemm)

    # 9. Validate our exact Wave 2 CLI flags & sparse_topk_small JIT build!
    def _test_wave2_preflight():
        res: dict[str, Any] = {}
        if rank == 0:
            try:
                sys.path.insert(0, "/opt/tinfoil")
                from single_use import supervisor

                sample_args = [
                    "/tinfoil/mpk/mpk-dummy",
                    "--served-model-name", "deepseek-v4-1-flash-1214",
                    "--tokenizer-mode", "deepseek_v41",
                    "--tensor-parallel-size", "4",
                    "--safetensors-load-strategy", "prefetch",
                    "--attention-backend", "FLASHINFER_MLA_SPARSE_DSV41",
                    "--kv-cache-dtype", "fp8",
                    "--mm-encoder-tp-mode", "data",
                    "--engram-config", '{"cpu_offload":false}',
                    "--tool-call-parser", "deepseek_v41",
                    "--enable-auto-tool-choice",
                    "--reasoning-parser", "deepseek_v41",
                    "--reasoning-effort-map", '{"minimal":"low","medium":"high"}',
                    "--override-generation-config", '{"temperature":1.0,"top_p":1.0,"max_new_tokens":131072}',
                    "--enable-force-include-usage",
                    "--enable-prompt-tokens-details",
                    "--enable-prefix-caching",
                    "--scheduling-policy", "priority",
                    "--allowed-media-domains", "disabled.invalid",
                    "--disable-custom-all-reduce",
                    "--max-model-len", "1048576",
                    "--max-num-seqs", "64",
                    "--max-num-batched-tokens", "8192",
                    "--prefill-schedule-interval", "4",
                    "--gpu-memory-utilization", "0.92",
                    "--compilation-config", '{"mode":0,"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1,2,4,8,16,32,64],"prefill_cudagraph_capture_token_sizes":[512,1024,2048,4096,8192],"pass_config":{"fuse_allreduce_rms":false}}',
                    "--speculative-config", '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":false}',
                    "--attention-config", '{"indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}',
                    "--kernel-config", '{"enable_flashinfer_autotune":true,"enable_jit_warmup":true,"sparse_indexer_topk_backend":"deep_select"}',
                    "--async-scheduling",
                    "--async-scheduling-depth", "4",
                    "--additional-config", '{"decode_backend":"latency_specialized","dspark_fused_markov":true}',
                    "--long-prefill-token-threshold", "4096",
                    "--port", "8001",
                ]
                parsed = supervisor.parse_serve_arguments(sample_args)
                res["cli_parse"] = {
                    "ok": True,
                    "tp": parsed.tensor_parallel_size,
                    "dp": getattr(parsed, "data_parallel_size", 1),
                    "attn_backend": str(getattr(parsed, "attention_backend", None)),
                    "additional_config": getattr(parsed, "additional_config", None),
                }
            except BaseException as exc:
                res["cli_parse"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            try:
                from vllm.models.deepseek_v41.nvidia.specialized_decode.attention import sparse_topk_small

                op = sparse_topk_small.build(local_rank)
                res["sparse_topk_small_jit"] = {"ok": op is not None}
            except BaseException as exc:
                res["sparse_topk_small_jit"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}
        return res

    _run_step("wave2_preflight", _test_wave2_preflight)

    dist.barrier(group=tp.cpu_group)
    if rank == 0:
        report["status"] = "done"
        report["finished_at"] = time.time()
        _write_json_atomic(REPORT_PATH, report)
        print("cc_p2p_probe: ALL PROBES COMPLETE", flush=True)
    dist.destroy_process_group()


def _run_diag_serve(serve_args: list[str]) -> None:
    """R&D startup log capture wrapper.

    Binds 0.0.0.0:8001 serving:
      - GET /health  -> 200 ok
      - GET /metrics -> JSON with child status, elapsed_s, sidecar health, and
                        log_head / log_tail, gated by constant-time METRICS_API_KEY
    while launching `/opt/tinfoil/launch.py` on port 8002 (SIDECAR_LISTEN=8002)
    with the exact production Gen-2 sidecar + single-use + vLLM command line.
    """
    import urllib.request

    metrics_key = os.environ.get("METRICS_API_KEY", "")
    if not metrics_key:
        print("cc_p2p_probe --diag-serve: METRICS_API_KEY missing", file=sys.stderr, flush=True)
        sys.exit(2)

    diag_log = Path("/tmp/diag_serve.log")
    diag_state: dict[str, Any] = {
        "mode": "diag_serve",
        "status": "starting",
        "started_at": time.time(),
        "args": serve_args,
        "returncode": None,
        "child_pid": None,
    }

    child_env = dict(os.environ)
    child_env["SIDECAR_LISTEN"] = "8002"
    child_env["PYTHONUNBUFFERED"] = "1"
    # Replace --port 8001 with --port 8002 if present
    rewritten: list[str] = []
    i = 0
    while i < len(serve_args):
        if serve_args[i] == "--port" and i + 1 < len(serve_args):
            rewritten.extend(["--port", "8002"])
            i += 2
        else:
            rewritten.append(serve_args[i])
            i += 1
    cmd = [sys.executable, "-I", "/opt/tinfoil/launch.py", *rewritten]

    def _runner() -> None:
        t0 = time.time()
        diag_state["status"] = "running"
        diag_state["cmd"] = cmd
        try:
            with diag_log.open("wb") as logf:
                proc = subprocess.Popen(
                    cmd,
                    env=child_env,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                )
                diag_state["child_pid"] = proc.pid
                rc = proc.wait()
            diag_state["returncode"] = rc
            diag_state["status"] = "exited_ok" if rc == 0 else "exited_error"
            diag_state["elapsed_s"] = round(time.time() - t0, 3)
        except Exception as exc:
            diag_state["status"] = "spawn_error"
            diag_state["error"] = repr(exc)
            diag_state["traceback"] = traceback.format_exc()
            diag_state["elapsed_s"] = round(time.time() - t0, 3)

    threading.Thread(target=_runner, daemon=True).start()
    expected_auth = f"Bearer {metrics_key}".encode("utf-8")

    class DiagHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                body = b"ok\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/metrics":
                auth = self.headers.get("Authorization", "").encode("utf-8")
                if not hmac.compare_digest(auth, expected_auth):
                    body = b'{"error":"unauthorized"}\n'
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                payload = dict(diag_state)
                payload["now"] = time.time()
                payload["uptime_s"] = round(payload["now"] - diag_state["started_at"], 2)
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8002/health", timeout=1.5) as resp:
                        payload["sidecar_health_code"] = resp.status
                        payload["sidecar_health_body"] = resp.read(256).decode("utf-8", errors="replace")
                except Exception as exc:
                    payload["sidecar_health_code"] = None
                    payload["sidecar_health_err"] = str(exc)[:200]
                if diag_log.is_file():
                    raw = diag_log.read_bytes()
                    payload["log_bytes"] = len(raw)
                    payload["log_head"] = raw[:12000].decode("utf-8", errors="replace")
                    payload["log_tail"] = raw[-40000:].decode("utf-8", errors="replace")
                body = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            body = b'{"error":"not_found"}\n'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("0.0.0.0", 8001), DiagHandler)
    print("cc_p2p_probe --diag-serve: listening on 0.0.0.0:8001", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _run_worker_main()
    elif len(sys.argv) > 1 and sys.argv[1] == "--diag-serve":
        _run_diag_serve(sys.argv[2:])
    else:
        _run_coordinator()
