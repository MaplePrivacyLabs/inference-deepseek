"""Unit tests for Gen-2 DEP4 extensions to single_use/{engine,relay,core_client,supervisor,confine}.py."""

from __future__ import annotations

import asyncio
import ctypes
import importlib
import socket
import struct
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import msgspec  # noqa: E402
from single_use import engine as su_engine, wire  # noqa: E402


class FakeFinishReason:
    STOP = "stop"


class FakeOutput(msgspec.Struct):
    request_id: str
    new_token_ids: list[int]
    finish_reason: str | None = None
    prefill_stats: object | None = None


class FakeOutputs(msgspec.Struct):
    engine_index: int = 0
    outputs: list[FakeOutput] = []
    timestamp: float = 0.0
    weight_version: str | None = None


class FakeRequest(msgspec.Struct):
    request_id: str
    prompt_token_ids: list[int] | None = None
    sampling_params: object | None = None
    arrival_time: float = 0.0
    data_parallel_rank: int | None = None
    resumable: bool = False
    external_req_id: str | None = None


def _install_fake_vllm_modules():
    """Install lightweight stub `vllm` modules so single_use runs without GPU/torch."""
    saved = {name: sys.modules[name] for name in list(sys.modules) if name == "vllm" or name.startswith("vllm.")}

    class FakeIterationStats:
        def __init__(self):
            self.num_generation_tokens = 0
            self.finished_requests = []

        def update_from_output(self, output, *_args):
            self.num_generation_tokens += len(output.new_token_ids)

        def update_from_finished_request(self, *, request_id, **_kwargs):
            self.finished_requests.append(request_id)

    class FakeRequestStateStats:
        def __init__(self, arrival_time=0.0):
            self.arrival_time = arrival_time

    class FakeLoRARequestStates:
        pass

    class FakeEncoder:
        def encode(self, obj):
            return [msgspec.msgpack.encode(obj)]

    class FakeDecoder:
        def __init__(self, typ):
            self.typ = typ

        def decode(self, parts):
            return msgspec.msgpack.decode(parts[0], type=self.typ)

    class FakeEngineCoreClient:
        pass

    class FakeEngineDeadError(Exception):
        pass

    def _make_mod(name: str, **attrs):
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod
        return mod

    _make_mod("vllm", __version__="0.35.0")
    _make_mod(
        "vllm.envs",
        VLLM_MAX_NUM_BAD_WORDS=128,
        VLLM_MAX_BAD_WORDS_TOTAL_TOKENS=1024,
        VLLM_DISABLE_STRUCTURED_OUTPUT_REGEX=False,
    )
    _make_mod("vllm.v1")
    _make_mod(
        "vllm.v1.engine",
        EngineCoreOutput=FakeOutput,
        EngineCoreOutputs=FakeOutputs,
        EngineCoreRequest=FakeRequest,
        FinishReason=FakeFinishReason,
    )
    _make_mod(
        "vllm.v1.engine.core_client",
        EngineCoreClient=FakeEngineCoreClient,
        _with_packed_prompt=lambda req: req,
    )
    _make_mod("vllm.v1.engine.exceptions", EngineDeadError=FakeEngineDeadError)
    _make_mod("vllm.v1.metrics")
    _make_mod(
        "vllm.v1.metrics.stats",
        IterationStats=FakeIterationStats,
        LoRARequestStates=FakeLoRARequestStates,
        RequestStateStats=FakeRequestStateStats,
    )
    _make_mod(
        "vllm.v1.serial_utils",
        MsgpackDecoder=FakeDecoder,
        MsgpackEncoder=FakeEncoder,
    )
    return saved, SimpleNamespace(
        Output=FakeOutput,
        Outputs=FakeOutputs,
        Request=FakeRequest,
        FinishReason=FakeFinishReason,
        Encoder=FakeEncoder,
        Decoder=FakeDecoder,
    )


def _restore_vllm_modules(saved: dict):
    for name in list(sys.modules):
        if name == "vllm" or name.startswith("vllm."):
            del sys.modules[name]
    sys.modules.update(saved)


class FakeDPEngineCore:
    def __init__(self) -> None:
        self.outputs_queue: asyncio.Queue = asyncio.Queue()
        self.added: list = []
        self.aborted: list[str] = []

    async def add_request_async(self, request) -> None:
        self.added.append(request)

    async def abort_requests_async(self, names: list[str]) -> None:
        self.aborted.extend(names)


class FakeLoggerManager:
    def __init__(self) -> None:
        self.recorded_by_rank: dict[int, int] = {}

    def record(self, engine_idx, scheduler_stats, iteration_stats) -> None:
        self.recorded_by_rank[engine_idx] = (
            self.recorded_by_rank.get(engine_idx, 0) + iteration_stats.num_generation_tokens
        )


def _fake_dp_engine(dp_size: int = 4) -> SimpleNamespace:
    cache = SimpleNamespace(num_gpu_blocks=64, block_size=128)
    model = SimpleNamespace(max_model_len=1048576, max_logprobs=20, get_vocab_size=lambda: 129280)
    parallel = SimpleNamespace(data_parallel_size=dp_size)
    return SimpleNamespace(
        vllm_config=SimpleNamespace(model_config=model, cache_config=cache, parallel_config=parallel),
        model_config=model,
        renderer=SimpleNamespace(tokenizer=SimpleNamespace(max_token_id=129279)),
        engine_core=FakeDPEngineCore(),
        logger_manager=FakeLoggerManager(),
    )


class SingleUseDEP4Tests(unittest.TestCase):
    def setUp(self):
        self._saved, self.stubs = _install_fake_vllm_modules()
        for mod in ("single_use.relay", "single_use.core_client"):
            sys.modules.pop(mod, None)
        self.relay_mod = importlib.import_module("single_use.relay")
        self.core_mod = importlib.import_module("single_use.core_client")

    def tearDown(self):
        for mod in ("single_use.relay", "single_use.core_client"):
            sys.modules.pop(mod, None)
        _restore_vllm_modules(self._saved)

    def test_engine_prepare_serve_argv_forces_single_api_server(self):
        argv = su_engine.prepare_serve_argv(["/tinfoil/mpk/x", "--data-parallel-size", "4"])
        self.assertEqual(
            argv, ["vllm", "serve", "/tinfoil/mpk/x", "--data-parallel-size", "4", "--api-server-count", "1"]
        )
        # Does not duplicate when already provided in either dash or underscore form.
        already = su_engine.prepare_serve_argv(["/tinfoil/mpk/x", "--api-server-count", "1"])
        self.assertEqual(already.count("--api-server-count"), 1)
        already_eq = su_engine.prepare_serve_argv(["/tinfoil/mpk/x", "--api_server_count=1"])
        self.assertEqual(already_eq, ["vllm", "serve", "/tinfoil/mpk/x", "--api_server_count=1"])

    def test_relay_greeting_reports_data_parallel_size(self):
        async def scenario():
            for dp_size in (1, 4):
                relay = self.relay_mod.Relay(_fake_dp_engine(dp_size), ("generate",))
                ours, theirs = socket.socketpair()
                _, _conn = await asyncio.get_running_loop().create_unix_connection(
                    lambda: self.relay_mod._Connection(relay, 1), sock=theirs
                )
                reader, writer = await asyncio.open_unix_connection(sock=ours)
                wire.write_frame(writer, wire.HELLO)
                await writer.drain()
                kind, parts = await asyncio.wait_for(wire.read_frame(reader), 5)
                self.assertEqual(kind, wire.HELLO)
                described = msgspec.msgpack.decode(parts[0])
                self.assertEqual(described["data_parallel_size"], dp_size)
                writer.close()

        asyncio.run(scenario())

    def test_relay_routes_valid_dp_ranks_and_dispatches_multi_rank_outputs(self):
        async def scenario():
            engine = _fake_dp_engine(dp_size=4)
            relay = self.relay_mod.Relay(engine, ("generate",))
            relay.tap()

            ours, theirs = socket.socketpair()
            _, conn = await asyncio.get_running_loop().create_unix_connection(
                lambda: self.relay_mod._Connection(relay, 7), sock=theirs
            )
            reader, writer = await asyncio.open_unix_connection(sock=ours)

            # Send 4 pinned requests (ranks 0..3) + 1 unpinned (None).
            for idx, rank in enumerate((0, 1, 2, 3, None)):
                req = self.stubs.Request(
                    request_id=f"req-{idx}",
                    prompt_token_ids=[1, 2, 3],
                    data_parallel_rank=rank,
                )
                wire.write_frame(writer, wire.ADD, self.stubs.Encoder().encode(req))
            await writer.drain()
            await asyncio.sleep(0.05)

            self.assertEqual(len(engine.engine_core.added), 5)
            self.assertEqual(
                [r.data_parallel_rank for r in engine.engine_core.added],
                [0, 1, 2, 3, None],
            )
            self.assertEqual(
                [r.request_id for r in engine.engine_core.added],
                ["7-req-0", "7-req-1", "7-req-2", "7-req-3", "7-req-4"],
            )

            # Emit outputs from different DP engine_index values (0..3) and verify demux + metrics.
            for rank in (0, 1, 2, 3):
                out = self.stubs.Outputs(
                    engine_index=rank,
                    outputs=[
                        self.stubs.Output(
                            request_id=f"7-req-{rank}",
                            new_token_ids=[10 + rank],
                            finish_reason=self.stubs.FinishReason.STOP,
                        )
                    ],
                )
                engine.engine_core.outputs_queue.put_nowait(out)

            received_ranks = []
            for _ in range(4):
                kind, parts = await asyncio.wait_for(wire.read_frame(reader), 5)
                self.assertEqual(kind, wire.OUTPUT)
                decoded = self.stubs.Decoder(self.stubs.Outputs).decode(parts)
                received_ranks.append((decoded.engine_index, decoded.outputs[0].request_id))
            self.assertEqual(
                received_ranks,
                [(0, "req-0"), (1, "req-1"), (2, "req-2"), (3, "req-3")],
            )
            self.assertEqual(engine.logger_manager.recorded_by_rank, {0: 1, 1: 1, 2: 1, 3: 1})

            writer.close()
            await asyncio.wait_for(conn.served, 5)
            self.assertEqual(len(engine.engine_core.aborted), 5)

        asyncio.run(scenario())

    def test_relay_refuses_invalid_dp_rank_belt_and_suspenders(self):
        async def check_rejected(dp_size: int, bad_rank):
            engine = _fake_dp_engine(dp_size=dp_size)
            relay = self.relay_mod.Relay(engine, ("generate",))
            ours, theirs = socket.socketpair()
            _, conn = await asyncio.get_running_loop().create_unix_connection(
                lambda: self.relay_mod._Connection(relay, 1), sock=theirs
            )
            _, writer = await asyncio.open_unix_connection(sock=ours)
            req = self.stubs.Request(
                request_id="bad",
                prompt_token_ids=[1],
                data_parallel_rank=bad_rank,
            )
            wire.write_frame(writer, wire.ADD, self.stubs.Encoder().encode(req))
            await writer.drain()
            await asyncio.wait_for(conn.served, 5)
            writer.close()
            self.assertEqual(engine.engine_core.added, [])

        for dp_size, bad_rank in ((4, -1), (4, 4), (4, 99), (1, 0)):
            with self.subTest(dp_size=dp_size, bad_rank=bad_rank):
                asyncio.run(check_rejected(dp_size, bad_rank))

    def test_worker_core_client_tracks_dp_ranks(self):
        c1 = self.core_mod.WorkerCoreClient()
        c2 = self.core_mod.WorkerCoreClient()
        self.assertEqual(c1.engine_ranks_managed, (0,))
        self.assertEqual(c1.get_engine_ranks(), [0])
        self.assertFalse(c1.dp_engines_running())
        c1.engine_ranks_managed = (0, 1, 2, 3)
        self.assertEqual(c1.get_engine_ranks(), [0, 1, 2, 3])
        self.assertEqual(c2.engine_ranks_managed, (0,))

    def test_seccomp_policy_invariants(self):
        # On macOS (no Linux prctl symbol in libc), stub ctypes.CDLL while loading confine
        # so we can still verify the exact compiled x86_64/arm64 seccomp BPF program.
        fake_libc = SimpleNamespace(
            prctl=SimpleNamespace(restype=None, argtypes=None),
            syscall=SimpleNamespace(restype=None, argtypes=None),
        )
        sys.modules.pop("single_use.confine", None)
        if sys.platform == "linux":
            confine = importlib.import_module("single_use.confine")
        else:
            with mock.patch.object(ctypes, "CDLL", return_value=fake_libc):
                confine = importlib.import_module("single_use.confine")
        try:
            # Traced specifically on vLLM 0.35.0, Python 3.14 (our exact container runtime).
            self.assertEqual(confine.CANDIDATES_TRACED_ON, "vLLM 0.35.0, Python 3.14")
            # Assemble x86_64 BPF filter for both refuse=True (our prod setting) and refuse=False.
            strict_prog = confine._filter_program(1234, refuse=True)
            default_prog = confine._filter_program(1234, refuse=False)
            strict_bpf = confine._assemble(strict_prog)
            default_bpf = confine._assemble(default_prog)
            self.assertGreater(len(strict_bpf), len(default_bpf))
            self.assertEqual(len(strict_bpf) % 8, 0)
            self.assertIn(("label", "refuse_unlisted"), strict_prog)
            self.assertNotIn(("label", "refuse_unlisted"), default_prog)
            # Dangerous syscalls must remain explicitly denied.
            for dangerous in ("ptrace", "mount", "execve", "socket", "connect", "bind", "listen"):
                self.assertIn(dangerous, confine.DENIED_SYSCALLS)
        finally:
            if sys.platform != "linux":
                sys.modules.pop("single_use.confine", None)

    def test_supervisor_source_scales_dp_ranks_and_max_workers(self):
        src = (ROOT / "single_use" / "supervisor.py").read_text(encoding="utf-8")
        self.assertIn('dp_size = max(int(hello.get("data_parallel_size", 1)), 1)', src)
        self.assertIn("core.engine_ranks_managed = tuple(range(dp_size))", src)
        self.assertIn(
            "running = engine.vllm_config.scheduler_config.max_num_seqs * max(len(core.engine_ranks_managed), 1)",
            src,
        )


if __name__ == "__main__":
    unittest.main()
