"""Start the stock vLLM server and let the gate reach its engine."""

import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from single_use.relay import Relay  # noqa: E402


def _has_flag(argv: list[str], flag: str) -> bool:
    canonical = "--" + flag.removeprefix("--").replace("_", "-")
    for arg in argv:
        if not arg.startswith("--"):
            continue
        name = "--" + arg.split("=", 1)[0].removeprefix("--").replace("_", "-")
        if name == canonical:
            return True
    return False


def prepare_serve_argv(argv: list[str]) -> list[str]:
    """Ensure `vllm serve` stays in-process (even for --data-parallel-size > 1) so Relay mounts."""
    args = list(argv)
    if not _has_flag(args, "--api-server-count"):
        args.extend(["--api-server-count", "1"])
    return ["vllm", "serve", *args]


def install() -> None:
    import vllm.entrypoints.launchers.api_server.entry as entry

    init_app_state = entry.init_app_state

    async def init_app_state_and_relay(engine_client, state, args, supported_tasks=None):
        await init_app_state(engine_client, state, args, supported_tasks)
        state.single_use_relay = Relay(engine_client, supported_tasks or ())
        await state.single_use_relay.start()

    entry.init_app_state = init_app_state_and_relay


def main() -> None:
    from vllm.entrypoints.cli.main import main as vllm_main

    os.environ["VLLM_USE_RUST_FRONTEND"] = "0"
    install()
    sys.argv = prepare_serve_argv(sys.argv[1:])
    vllm_main()


if __name__ == "__main__":
    main()
