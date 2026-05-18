"""
Stochastic Weight Averaging (SWA) of multiple Gemma4 checkpoints.
Loads safetensors weights from each source ckpt, averages parameters, writes
new HF-format ckpt directory + stub .pth + symlinks for config.yaml and
dataset_stats.pkl so the eval pipeline can load it like a normal ckpt.

Usage:
  uv run python scripts/swa_average_ckpts.py \\
      --sources /path/to/h21c.../model_15 /path/to/h24.../model_16 \\
                /path/to/h24.../model_17 /path/to/h24.../model_18 \\
      --out /path/to/swa_m15_m16_m17_m18
"""

import argparse
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True,
                        help="model_X HF-format dirs (containing model.safetensors)")
    parser.add_argument("--out", required=True,
                        help="Output dir to create. Will contain stub .pth + model_swa/ subdir + symlinks.")
    parser.add_argument("--name", default="model_swa",
                        help="Name for the inner model dir (default: model_swa).")
    parser.add_argument("--config-yaml-source", default=None,
                        help="Where to symlink config.yaml from. Defaults to parent of first source.")
    parser.add_argument("--dataset-stats-source", default=None,
                        help="Where to symlink dataset_stats.pkl from. Defaults to parent of first source.")
    args = parser.parse_args()

    for s in args.sources:
        st_path = os.path.join(s, "model.safetensors")
        if not os.path.isfile(st_path):
            print(f"[err] missing safetensors: {st_path}", file=sys.stderr)
            sys.exit(1)

    n_sources = len(args.sources)
    out_dir = args.out
    inner_dir = os.path.join(out_dir, args.name)
    os.makedirs(inner_dir, exist_ok=True)

    print(f"[swa] averaging {n_sources} ckpts into {inner_dir}", flush=True)

    # Incremental average to bound memory.
    agg = {}
    for i, src in enumerate(args.sources):
        st_path = os.path.join(src, "model.safetensors")
        print(f"[swa] {i+1}/{n_sources}: loading {st_path}", flush=True)
        sd = load_file(st_path)
        for k, v in sd.items():
            vf = v.float()
            if k not in agg:
                agg[k] = vf / n_sources
            else:
                agg[k] += vf / n_sources
        del sd
        print(f"[swa]   keys so far: {len(agg)}", flush=True)

    # Cast back to bf16 (same as inputs).
    print("[swa] casting to bf16", flush=True)
    agg_bf16 = {k: v.to(dtype=torch.bfloat16) for k, v in agg.items()}
    del agg

    out_safetensors = os.path.join(inner_dir, "model.safetensors")
    print(f"[swa] saving averaged safetensors to {out_safetensors}", flush=True)
    save_file(agg_bf16, out_safetensors)

    # Copy non-weight files (config.json, tokenizer files, etc.) from first source.
    src_dir = args.sources[0]
    for fname in os.listdir(src_dir):
        if fname == "model.safetensors":
            continue
        sp = os.path.join(src_dir, fname)
        dp = os.path.join(inner_dir, fname)
        if os.path.isfile(sp) and not os.path.exists(dp):
            shutil.copy2(sp, dp)
            print(f"[swa] copied {fname}", flush=True)

    # Create stub .pth so the eval loader's torch.load(.pth) works.
    # The loader only reads `epoch` from this dict if from_pretrained is used.
    stub_pth = os.path.join(out_dir, f"{args.name}.pth")
    torch.save({"epoch": 0, "swa_sources": args.sources}, stub_pth)
    print(f"[swa] wrote stub {stub_pth}", flush=True)

    # Symlink config.yaml and dataset_stats.pkl from first source's parent.
    config_src = args.config_yaml_source or os.path.join(
        os.path.dirname(src_dir), "config.yaml"
    )
    stats_src = args.dataset_stats_source or os.path.join(
        os.path.dirname(src_dir), "dataset_stats.pkl"
    )
    for tgt_name, src_path in [("config.yaml", config_src), ("dataset_stats.pkl", stats_src)]:
        dp = os.path.join(out_dir, tgt_name)
        if os.path.exists(dp) or os.path.islink(dp):
            os.remove(dp)
        if os.path.exists(src_path):
            os.symlink(src_path, dp)
            print(f"[swa] symlink {tgt_name} -> {src_path}", flush=True)
        else:
            print(f"[swa] WARNING: {src_path} not found; eval may break", flush=True)

    print(f"[swa] done. eval --model_path {stub_pth}", flush=True)


if __name__ == "__main__":
    main()
