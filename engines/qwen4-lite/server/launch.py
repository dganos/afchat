"""Start options of the server, and how its parts are put together."""
from __future__ import annotations

import argparse
import ctypes
import logging
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Callable, Sequence

from .api import Server, build_app
from .chatformat import ChatFormat, load_official_encoder
from .engine import Engine, EngineError
from .grammar import Grammars
from .scheduler import Scheduler
from .tokenizer import Tokenizer

log = logging.getLogger("q4.server")

STANDIN_NAME = "TEST-ONLY stand-in renderer (not the official chat encoder)"


class StartError(Exception):
    """The server cannot start with these options."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m server", description="HTTP server of qwen4-lite.")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="port to listen on (default 8080)")
    ap.add_argument("--alias", default="qwen4-35b-a3b", help="model name that /props reports")
    ap.add_argument("--model-path", default=None, help="model file that /props reports (default: --weights)")
    ap.add_argument("--model-dir", required=True,
                    help="folder with the model's tokenizer data: tiktoken.model and tokenizer_config.json")
    ap.add_argument("--encoder", default=None,
                    help="path of the model's official chat encoder file (encoding_qwen4.py). Its code runs "
                         "in this process")
    ap.add_argument("--test-only-standin-renderer", action="store_true",
                    help="TESTS ONLY: render prompts with the stand-in of this package in place of the "
                         "official encoder")
    ap.add_argument("--engine", choices=("q4", "fake"), default="q4",
                    help="q4: the model core (libq4.so) or the GPU engine (libq4gpu.so / q4gpu.dll). fake: pseudo-random logits, "
                         "for trying the server")
    ap.add_argument("--library", default=None, help="path of libq4.so, libq4gpu.so, or q4gpu.dll (engine q4)")
    ap.add_argument("--weights", default=None, help="weights file made by convert/q4convert.py (engine q4)")
    ap.add_argument("--tables", default=None, help="row-table file made by convert/q4convert.py (engine q4)")
    ap.add_argument("--slots", type=int, default=None,
                    help="number of slots (default 5; 1 with the GPU engine)")
    ap.add_argument("--ctx", type=int, default=16384, help="tokens of context for each slot (default 16384)")
    ap.add_argument("--snapshots", type=int, default=4,
                    help="with --snapshot-mem 0: state snapshots that the engine keeps for each slot, for prefix reuse "
                         "(default 4)")
    ap.add_argument("--snapshot-mem", type=int, default=None,
                    help="MiB for the engine's snapshot tree (default: 1024 on <=36 GiB RAM hosts, else 2048). "
                         "0: the old per-slot snapshots (--snapshots)")
    ap.add_argument("--snapshot-every", type=int, default=128,
                    help="with the snapshot tree: a snapshot every this many prompt tokens (a multiple of 8), besides "
                         "the end of the system turns, the start of the last user turn and the end of the prompt "
                         "(rounded down to a multiple of 8). 0: only those (default 128)")
    ap.add_argument("--reuse-generated", action="store_true",
                    help="with the snapshot tree: also reuse the tokens that the engine generated (a snapshot at the "
                         "end of every answer). Their bits differ a little from reading them as a prompt, so the "
                         "output of a request can then depend on what was cached. Default: off (the output has the "
                         "same bits whatever was cached)")
    ap.add_argument("--prompt-chunk", type=int, default=128,
                    help="most prompt tokens evaluated between two generation steps (default 128, the snapshot "
                         "spacing: the GPU engine reads each part but the last in wide steps with no LM head)")
    ap.add_argument("--wide-block", type=int, default=256,
                    help="GPU engine: positions of the largest wide prompt step, a multiple of 8 in 16..512, or 0 for "
                         "none (default 256, the fastest on the board; the output does not depend on it)")
    ap.add_argument("--draft", choices=("off", "lookup", "mtp", "both", "dflash2", "dflash2_both"), default="off",
                    help="draft tokens of the GPU engine, checked in one block with the token before them: lookup "
                         "(earlier text), mtp (the model's draft module, --mtp-file), both (lookup + mtp), "
                         "dflash2 (DFlash2 drafter, --dflash2-file), dflash2_both (lookup + dflash2). The output "
                         "is the same as with off (default off)")
    ap.add_argument("--mtp-file", default=None,
                    help="the draft module's file made by convert/q4convert.py --mtp-only (for --draft mtp and both)")
    ap.add_argument("--dflash2-file", default=None,
                    help="DFlash2 draft weights file made by convert/q4dflash2.py (.q4df; for --draft dflash2 and dflash2_both)")
    ap.add_argument("--draft-max", type=int, default=7, help="most draft tokens per step, 1..7 (default 7)")
    ap.add_argument("--draft-block", type=int, default=0,
                    help="0: the engine's adaptive block policy (default); 2..8: blocks of this size")
    ap.add_argument("--no-draft", action="store_true", help="never ask the engine for draft tokens (= --draft off)")
    ap.add_argument("--full-logits", action="store_true",
                    help="GPU engine: copy the logits of every step to the host. Default: only the argmax, and the "
                         "logits only where the sampler needs them (a grammar, sampling, penalties)")
    ap.add_argument("--compact-json", action="store_true",
                    help="limit JSON schema grammar whitespace to at most 1 space per delimiter (A/B opt-in)")
    ap.add_argument("--sse-ping-interval", type=int, default=30,
                    help="seconds of silence before a stream sends a ping line; -1: no pings (default 30)")
    ap.add_argument("--log-level", default="info", choices=("debug", "info", "warning", "error"))
    return ap.parse_args(argv)


def make_chat_format(tokenizer: Tokenizer, encoder: str | None, standin: bool) -> ChatFormat:
    """The chat format of the server. Without the official encoder file the server does not start, unless
    the test-only flag asks for the stand-in."""
    if encoder and standin:
        raise StartError("give either --encoder or --test-only-standin-renderer, not both")
    if encoder:
        return ChatFormat(load_official_encoder(encoder), tokenizer, f"official encoder: {encoder}")
    if not standin:
        raise StartError("no chat encoder: give --encoder PATH (the model's official encoding_qwen4.py). "
                         "For tests only, --test-only-standin-renderer uses the stand-in of this package")
    from .standin_test_only import StandInRenderer
    log.warning("TEST ONLY: prompts are rendered by the stand-in renderer, not by the official chat encoder")
    return ChatFormat(StandInRenderer, tokenizer, STANDIN_NAME)


def draft_mode(args: argparse.Namespace) -> str:
    """The draft mode the options ask for ("off" with --no-draft)."""
    return "off" if getattr(args, "no_draft", False) else getattr(args, "draft", "off")


def check_draft_options(args: argparse.Namespace, gpu: bool) -> None:
    mode = draft_mode(args)
    if mode != "off" and not gpu:
        raise StartError(f"--draft {mode} needs the GPU engine (--engine q4 with libq4gpu.so)")
    mtp_file = getattr(args, "mtp_file", None)
    dflash2_file = getattr(args, "dflash2_file", None)
    if mode in ("mtp", "both") and not mtp_file:
        raise StartError(f"--draft {mode} needs --mtp-file")
    if mtp_file and mode not in ("mtp", "both"):
        raise StartError("--mtp-file is only used with --draft mtp or both")
    if mode in ("dflash2", "dflash2_both") and not dflash2_file:
        raise StartError(f"--draft {mode} needs --dflash2-file")
    if dflash2_file and mode not in ("dflash2", "dflash2_both"):
        raise StartError("--dflash2-file is only used with --draft dflash2 or dflash2_both")
    if not 1 <= getattr(args, "draft_max", 7) <= 7:
        raise StartError("--draft-max must be 1..7")
    block = getattr(args, "draft_block", 0)
    if block != 0 and not 2 <= block <= 8:
        raise StartError("--draft-block must be 0 or 2..8")


def host_total_ram_bytes() -> int | None:
    """Total physical host RAM in bytes, or None if unavailable."""
    if os.name == "nt":
        class _MemStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]
        st = _MemStatusEx()
        st.dwLength = ctypes.sizeof(_MemStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return int(st.ullTotalPhys)
        return None
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (OSError, ValueError, AttributeError):
        return None


def resolve_snapshot_mem(args: argparse.Namespace) -> int:
    """Default --snapshot-mem: 1024 MiB on <=36 GiB RAM hosts, else 2048 MiB."""
    val = getattr(args, "snapshot_mem", None)
    if val is not None:
        return int(val)
    total = host_total_ram_bytes()
    if total is not None and total <= 36 * (1 << 30):
        args.snapshot_mem = 1024
        log.info("host RAM %.1f GiB <= 36 GiB: defaulting --snapshot-mem to 1024 MiB", total / (1 << 30))
        return 1024
    args.snapshot_mem = 2048
    return 2048


def resolve_library(args: argparse.Namespace) -> None:
    """Resolve --library path (auto-detecting local build-win/q4gpu.dll or build-device/libq4gpu.so if omitted)."""
    if getattr(args, "engine", "q4") != "q4":
        return
    engine_root = Path(__file__).resolve().parent.parent
    lib = getattr(args, "library", None)
    if lib:
        from .q4_engine import resolve_library_path
        args.library = resolve_library_path(lib)
        return
    candidates = (
        [engine_root / "board" / "build-win" / "q4gpu.dll", engine_root / "build" / "q4.dll"]
        if os.name == "nt"
        else [engine_root / "board" / "build-device" / "libq4gpu.so", engine_root / "build" / "libq4.so"]
    )
    for cand in candidates:
        if cand.is_file():
            args.library = str(cand)
            return


def snapshot_mem(args: argparse.Namespace) -> int:
    """Bytes of the snapshot tree (0: none)."""
    return max(0, resolve_snapshot_mem(args)) << 20


def engine_factory(args: argparse.Namespace, n_vocab: int) -> Callable[[], Engine]:
    """A function that loads the engine. The scheduler calls it in the engine thread."""
    if args.engine == "fake":
        def make_fake() -> Engine:
            from .fake_engine import FakeEngine
            return FakeEngine(n_vocab, n_ctx=args.ctx, n_slots=args.slots, max_marks=args.snapshots,
                              snapshot_mem=snapshot_mem(args), snapshot_exact=not getattr(args, "reuse_generated", False))
        return make_fake
    resolve_library(args)
    missing = [name for name in ("library", "weights", "tables") if not getattr(args, name)]
    if missing:
        raise StartError("engine q4 needs " + ", ".join(f"--{name}" for name in missing))

    from .q4_engine import is_gpu_library
    gpu = is_gpu_library(args.library)
    mode = draft_mode(args)
    extra = {}
    if gpu:
        extra = {"draft_mode": mode, "mtp_file": getattr(args, "mtp_file", None),
                 "dflash2_file": getattr(args, "dflash2_file", None),
                 "draft_max": getattr(args, "draft_max", 7), "draft_block": getattr(args, "draft_block", 0),
                 "lazy_logits": not getattr(args, "full_logits", False), "wide_block": getattr(args, "wide_block", None)}

    def make_q4() -> Engine:
        from .q4_engine import Q4Engine
        engine = Q4Engine(args.library, args.weights, args.tables, n_ctx=args.ctx, n_slots=args.slots,
                          max_snapshots=args.snapshots, snapshot_mem=snapshot_mem(args),
                          snapshot_exact=not getattr(args, "reuse_generated", False), **extra)
        if engine.n_vocab != n_vocab:
            engine.close()
            raise EngineError(f"the model has {engine.n_vocab} tokens, the tokenizer has {n_vocab}")
        return engine
    return make_q4


def resolve_slots(args: argparse.Namespace) -> None:
    """The default of `--slots`: 5, but 1 for the GPU engine. Its slots share one sequence state on the device:
    a turn of another slot saves the whole state of one slot to host memory and loads that of the other."""
    gpu = False
    if args.engine == "q4" and args.library:
        from .q4_engine import is_gpu_library
        gpu = is_gpu_library(args.library)
    if args.slots is None:
        args.slots = 1 if gpu else 5
    elif gpu and args.slots > 1:
        log.warning("the GPU engine has one sequence state on the device: %d slots take turns with it, and every "
                    "turn of another slot saves and loads the whole state", args.slots)


def build_server(args: argparse.Namespace) -> Server:
    """Everything the HTTP application needs. The engine is loaded later, by the scheduler's thread."""
    resolve_library(args)
    resolve_slots(args)
    if args.slots < 1 or args.ctx < 16:
        raise StartError("--slots must be at least 1 and --ctx at least 16")
    gpu = False
    if args.engine == "q4" and args.library:
        from .q4_engine import is_gpu_library
        gpu = is_gpu_library(args.library)
    check_draft_options(args, gpu)
    if resolve_snapshot_mem(args) < 0:
        raise StartError("--snapshot-mem must be at least 0")
    every = getattr(args, "snapshot_every", 128)
    if every < 0 or every % 8:
        raise StartError("--snapshot-every must be 0 or a multiple of 8")
    tokenizer = Tokenizer(args.model_dir)
    chat = make_chat_format(tokenizer, args.encoder, args.test_only_standin_renderer)
    mode = draft_mode(args)
    scheduler = Scheduler(engine_factory(args, tokenizer.n_vocab), prompt_chunk=args.prompt_chunk,
                          draft=mode != "off", draft_log=mode != "off", reuse=snapshot_mem(args) > 0,
                          snapshot_every=every, reuse_generated=getattr(args, "reuse_generated", False))
    grammars = Grammars(tokenizer, compact_json=True if getattr(args, "compact_json", False) else None)
    return Server(tokenizer=tokenizer, chat=chat, grammars=grammars, scheduler=scheduler,
                  alias=args.alias, model_path=args.model_path or args.weights or args.engine,
                  n_ctx=args.ctx, n_slots=args.slots, ping_sec=args.sse_ping_interval)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        server = build_server(args)
    except (StartError, OSError, ValueError, ImportError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    import uvicorn
    http = uvicorn.Server(uvicorn.Config(build_app(server), host=args.host, port=args.port,
                                         log_level=args.log_level))
    failed = threading.Event()

    def watch_load() -> None:
        """When the engine cannot be loaded, the process ends (as llama-server does)."""
        server.scheduler.ready.wait()
        if server.scheduler.error is not None:
            log.error("the engine could not be loaded: %s", server.scheduler.error)
            failed.set()
            http.should_exit = True
        else:
            log.info("the engine is loaded: %d slots, %d tokens each; chat format: %s",
                     server.n_slots, server.n_ctx, server.chat.name)

    def stop_serving(*_: object) -> None:
        http.should_exit = True

    # While it serves, uvicorn handles SIGINT and SIGTERM itself (it finishes the open requests). Afterwards
    # it sends the signal once more, to the handler that was set before: with Python's own handler the
    # process would end as "killed by a signal". llama-server ends with exit code 0 after a stop signal
    # (`tools/server/server.cpp:877-890`) and with 1 when the model cannot be loaded (`823-829`).
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop_serving)
    threading.Thread(target=watch_load, name="q4-load-watch", daemon=True).start()
    http.run()
    return 1 if failed.is_set() else 0
