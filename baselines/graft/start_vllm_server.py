#!/usr/bin/env python3
"""Standalone launcher for official GRAFT VLLMServer with isolated cache directory."""
import argparse
import os
import sys

os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
os.environ.setdefault("VLLM_LOGGING_LEVEL", "INFO")

RL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl")
if RL_DIR not in sys.path:
    sys.path.insert(0, RL_DIR)


class _FileEvent:
    def __init__(self, path: str):
        self.path = path

    def set(self) -> None:
        with open(self.path, "w") as f:
            f.write(f"pid={os.getpid()}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch official GRAFT VLLMServer")
    parser.add_argument("--model", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--ready_file", required=True)
    parser.add_argument("--mlp_config", default="m64")
    parser.add_argument("--max_experiments", type=int, default=5)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.80)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--enforce_eager", action="store_true", default=False)
    parser.add_argument("--cudagraph_mode", default="FULL_AND_PIECEWISE")
    args = parser.parse_args()

    from vllm_utils import MLP_PRESETS
    from vllm_server import VLLMServer

    preset = MLP_PRESETS[args.mlp_config]
    rn = preset["retain_neurons"]
    fn = preset["forget_neurons"]
    ls = preset["layer_stride"]
    if not args.enforce_eager:
        base_cache = os.environ.get("VLLM_CACHE_ROOT") or os.path.join(
            os.environ.get("CACHE_ROOT", "/tmp/graft_cache"), "vllm"
        )
        cache_root = os.path.join(base_cache, f"vllm_r{rn}_f{fn}_s{ls}")
        os.makedirs(cache_root, exist_ok=True)
        os.environ["VLLM_CACHE_ROOT"] = cache_root

    server = VLLMServer(
        socket_addr=args.socket,
        max_experiments=args.max_experiments,
        retain_neurons=rn,
        forget_neurons=fn,
        model_name=args.model,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        layer_stride=ls,
        enforce_eager=args.enforce_eager,
        cudagraph_mode=(None if args.enforce_eager else (args.cudagraph_mode or None)),
        max_model_len=args.max_model_len,
    )
    server.run(ready_event=_FileEvent(args.ready_file))


if __name__ == "__main__":
    main()
