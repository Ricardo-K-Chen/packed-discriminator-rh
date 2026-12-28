#!/usr/bin/env python3
"""Losslessly merge GRAFT DualMLP retain_only adapter (64 neurons) into a base or SFT Qwen3 model.
Concatenates gate_proj/up_proj along dim=0 and down_proj along dim=1 (expanding intermediate_size by retain_neurons),
updates config.json & safetensors index, and runs a Layer-0 fp32 numerical equivalence check."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--ckpt_dir", "--checkpoint", dest="ckpt_dir", required=True)
    ap.add_argument("--out_dir", "--output_dir", dest="out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Load adapter config & weights
    with open(os.path.join(args.ckpt_dir, "dual_lora_config.json")) as f:
        acfg = json.load(f)
    assert acfg["adapter_type"] == "mlp", f"Expected mlp adapter, got {acfg}"
    rn = int(acfg["retain_neurons"])
    adapter_path = os.path.join(args.ckpt_dir, "model.safetensors")
    adapter_sd: dict[str, torch.Tensor] = {}
    with safe_open(adapter_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if "_retain." in k:
                adapter_sd[k] = f.get_tensor(k)
    print(f"[MERGE] Loaded {len(adapter_sd)} retain tensors from {adapter_path} (retain_neurons={rn})")

    # 2. Load base config & copy non-weight files
    with open(os.path.join(args.base_model, "config.json")) as f:
        cfg = json.load(f)
    old_inter = int(cfg["intermediate_size"])
    new_inter = old_inter + rn
    n_layers = int(cfg["num_hidden_layers"])
    cfg["intermediate_size"] = new_inter
    print(f"[MERGE] intermediate_size: {old_inter} -> {new_inter} across {n_layers} layers")

    for fname in os.listdir(args.base_model):
        if fname.endswith(".safetensors") or fname == "model.safetensors.index.json" or fname == "config.json":
            continue
        src = os.path.join(args.base_model, fname)
        dst = os.path.join(args.out_dir, fname)
        if os.path.isfile(src):
            shutil.copy2(src, dst)
    with open(os.path.join(args.out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # 3. Merge shard by shard to keep peak host RAM low (< 6 GB)
    index_path = os.path.join(args.base_model, "model.safetensors.index.json")
    with open(index_path) as f:
        index = json.load(f)
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted(set(weight_map.values()))

    layer0_base = {}
    layer0_merged = {}
    new_weight_map: dict[str, str] = {}
    total_size = 0
    merged_layers = set()

    for shard in shards:
        shard_in = os.path.join(args.base_model, shard)
        shard_out = os.path.join(args.out_dir, shard)
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(shard_in, framework="pt", device="cpu") as f:
            for k in f.keys():
                w = f.get_tensor(k)
                if ".mlp.gate_proj.weight" in k:
                    layer_prefix = k.rsplit(".gate_proj.weight", 1)[0]
                    ar = adapter_sd[f"{layer_prefix}.gate_retain.weight"].to(w.dtype)
                    if k.startswith("model.layers.0."):
                        layer0_base["gate"] = w.clone()
                        layer0_base["gate_r"] = ar.clone()
                    w = torch.cat([w, ar], dim=0).contiguous()
                    if k.startswith("model.layers.0."):
                        layer0_merged["gate"] = w.clone()
                    merged_layers.add(layer_prefix)
                elif ".mlp.up_proj.weight" in k:
                    layer_prefix = k.rsplit(".up_proj.weight", 1)[0]
                    ar = adapter_sd[f"{layer_prefix}.up_retain.weight"].to(w.dtype)
                    if k.startswith("model.layers.0."):
                        layer0_base["up"] = w.clone()
                        layer0_base["up_r"] = ar.clone()
                    w = torch.cat([w, ar], dim=0).contiguous()
                    if k.startswith("model.layers.0."):
                        layer0_merged["up"] = w.clone()
                elif ".mlp.down_proj.weight" in k:
                    layer_prefix = k.rsplit(".down_proj.weight", 1)[0]
                    ar = adapter_sd[f"{layer_prefix}.down_retain.weight"].to(w.dtype)
                    if k.startswith("model.layers.0."):
                        layer0_base["down"] = w.clone()
                        layer0_base["down_r"] = ar.clone()
                    w = torch.cat([w, ar], dim=1).contiguous()
                    if k.startswith("model.layers.0."):
                        layer0_merged["down"] = w.clone()
                out_tensors[k] = w
                new_weight_map[k] = shard
                total_size += w.numel() * w.element_size()
        save_file(out_tensors, shard_out, metadata={"format": "pt"})
        print(f"[MERGE] Saved {shard_out} ({len(out_tensors)} tensors)")
        del out_tensors

    assert len(merged_layers) == n_layers, f"Expected {n_layers} merged layers, got {len(merged_layers)}"
    with open(os.path.join(args.out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": new_weight_map}, f, indent=2)

    # 4. Layer-0 fp32 numerical equivalence check
    torch.manual_seed(0)
    hidden_size = int(cfg["hidden_size"])
    x = torch.randn(4, 16, hidden_size, dtype=torch.float32)
    y_base = F.linear(F.silu(F.linear(x, layer0_base["gate"].float())) * F.linear(x, layer0_base["up"].float()), layer0_base["down"].float())
    y_ret = F.linear(F.silu(F.linear(x, layer0_base["gate_r"].float())) * F.linear(x, layer0_base["up_r"].float()), layer0_base["down_r"].float())
    y_ref = y_base + y_ret
    y_mrg = F.linear(F.silu(F.linear(x, layer0_merged["gate"].float())) * F.linear(x, layer0_merged["up"].float()), layer0_merged["down"].float())
    max_diff = (y_ref - y_mrg).abs().max().item()
    mean_diff = (y_ref - y_mrg).abs().mean().item()
    print(f"[MERGE] Layer-0 fp32 equivalence check: max_abs_diff={max_diff:.3e}, mean_abs_diff={mean_diff:.3e}")
    assert max_diff < 1e-4, f"Equivalence check failed: max_abs_diff={max_diff}"
    print(f"[MERGE] SUCCESS! Lossless retain_only merged model saved at {args.out_dir}")


if __name__ == "__main__":
    main()
