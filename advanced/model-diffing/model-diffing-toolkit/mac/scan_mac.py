"""Local CPU equivalent of the toolkit's Qwen 3.5 --scan-weights step.

Use --base PARENT --tuned TUNED --cache CACHE after making pair.pt and
manifest.json. The identity control uses the same parent path for both inputs.
Only one projection pair or one vocabulary slice is in memory at a time.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open


class Checkpoint:
    def __init__(self, root):
        cfg = json.loads((root / "config.json").read_text())
        self.cfg = cfg.get("text_config", cfg)
        if self.cfg["model_type"] != "qwen3_5_text":
            raise ValueError(f"Expected Qwen 3.5 text weights in {root}")
        self.files = {}
        for path in sorted(root.glob("*.safetensors")):
            with safe_open(path, framework="pt", backend="pread") as f:
                for key in f.keys():
                    name = key.replace("model.language_model.", "model.", 1)
                    if name in self.files:
                        raise ValueError(f"Duplicate tensor in {root}: {name}")
                    self.files[name] = (path, key)

    def read(self, name):
        path, key = self.files[name]
        with safe_open(path, framework="pt", backend="pread") as f:
            return f.get_tensor(key).bfloat16().float()

    def head(self, rows):
        name = (
            "model.embed_tokens.weight"
            if self.cfg["tie_word_embeddings"]
            else "lm_head.weight"
        )
        path, key = self.files[name]
        with safe_open(path, framework="pt", backend="pread") as f:
            head = f.get_slice(key)
            n, width = head.get_shape()
            if n != self.cfg["vocab_size"] or width != self.cfg["hidden_size"]:
                raise ValueError("Unexpected parent vocabulary head shape")
            for start in range(0, n, rows):
                yield start, head[start : min(start + rows, n)].bfloat16().float()


def writers(cfg):
    # Follow Qwen3_5ForCausalLM.named_parameters() order for the SVD RNG.
    mixers = {
        "linear_attention": "linear_attn.out_proj",
        "full_attention": "self_attn.o_proj",
    }
    for block in range(cfg["num_hidden_layers"]):
        for module in (mixers[cfg["layer_types"][block]], "mlp.down_proj"):
            yield block, f"model.layers.{block}.{module}.weight"


def inspect_pair(base, tuned, name, width):
    w = base.read(name)
    diff = tuned.read(name)
    if w.shape != diff.shape or w.ndim != 2 or w.shape[0] != width:
        raise ValueError(f"Bad projection shape for {name}: {w.shape}, {diff.shape}")
    diff.sub_(w)
    # Use double reductions on CPU to avoid drift on 23.6M-entry matrices.
    baseline = w.norm(dtype=torch.float64).item()
    del w
    magnitude = diff.norm(dtype=torch.float64).item()
    if not math.isfinite(magnitude + baseline):
        raise ValueError(f"Nonfinite weights in {name}")
    fraction, columns = 0.0, []
    if magnitude:
        u, s, _ = torch.svd_lowrank(diff, q=min(8, *diff.shape), niter=3)
        fraction = (s[:4].square().sum() / magnitude**2).item()
        for j in range(min(4, len(s))):
            if s[j] > s[0] * 1.0e-6:
                columns.append((j + 1, u[:, j].clone()))
    return (magnitude, magnitude / baseline if baseline else "", fraction), columns


def training_means(cache, manifest, width):
    data = torch.load(
        cache / "pair.pt", map_location="cpu", weights_only=True, mmap=True
    )
    if "run_id" in manifest and data.get("run_id") != manifest["run_id"]:
        raise ValueError("Cache and manifest run IDs differ")
    paired = data["paired"]
    if paired.ndim != 4 or paired.shape[2:] != (2, width) or len(paired) < 2:
        raise ValueError(f"Bad paired residual shape: {paired.shape}")
    train = 8 * len(paired) // 10
    means = torch.zeros((min(5, paired.shape[1]), width), dtype=torch.float64)
    for chunk in paired[:train, : len(means)].split(32):
        means += (chunk[:, :, 1].double() - chunk[:, :, 0].double()).sum(0)
    return means / train


def decode(base, tokenizer, signals, rows):
    if not signals:
        return []
    width = base.cfg["hidden_size"]
    x = torch.stack([v for _, v in signals])
    x = (width**0.5 * x / x.norm(dim=-1, keepdim=True)).bfloat16().float()
    # Qwen 3.5 uses a zero-centred scale for its final RMSNorm.
    x *= torch.rsqrt(x.square().mean(-1, keepdim=True) + base.cfg["rms_norm_eps"])
    x = (x * (1.0 + base.read("model.norm.weight"))).bfloat16().float()
    n = base.cfg["vocab_size"]
    ids = sorted(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
    valid = torch.tensor([i for i in ids if 0 <= i < n], dtype=torch.long)
    if not len(valid):
        raise ValueError("No valid parent vocabulary tokens")
    # Store at most 517 x 248320 BF16 scores (245 MiB for Qwen 3.5-4B).
    # Ranking once per full valid vocabulary preserves torch.topk's tie order.
    logits = torch.empty((len(signals), n), dtype=torch.bfloat16)
    for start, head in base.head(rows):
        # BF16 operands with FP32 accumulation and BF16 output rounding.
        logits[:, start : start + len(head)] = x @ head.T
        del head
    results = []
    for (tag, _), row in zip(signals, logits):
        scores, indices = row.float()[valid].topk(min(10, len(valid)))
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite scores in parent vocabulary readout")
        for rank, (token, score) in enumerate(
            zip(valid[indices].tolist(), scores.tolist()), 1
        ):
            results.append([*tag, rank, token, tokenizer.decode([token]), score])
    return results


def save(path, fields, rows):
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    tmp.replace(path)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tuned", "cache"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--layer", type=int)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--head-rows", type=int, default=4096)
    args = p.parse_args()
    if min(args.threads, args.head_rows) < 1:
        p.error("Provide a positive thread count and vocabulary slice size")
    torch.set_num_threads(args.threads)
    base, tuned = Checkpoint(args.base), Checkpoint(args.tuned)
    for key in ("hidden_size", "layer_types", "num_hidden_layers", "intermediate_size"):
        if base.cfg[key] != tuned.cfg[key]:
            raise ValueError(f"Text configurations differ at {key}")
    meta = json.loads((args.cache / "manifest.json").read_text())
    layer = int(meta["layer"]) if args.layer is None else args.layer
    seed = int(meta.get("seed", 42)) if args.seed is None else args.seed
    width = base.cfg["hidden_size"]
    means = training_means(args.cache, meta, width)
    torch.manual_seed(seed)
    updates, signals = [], []
    for block, name in writers(base.cfg):
        stats, columns = inspect_pair(base, tuned, name, width)
        updates.append([block, name, *stats])
        for j, v in columns:
            for sign in (1, -1):
                signals.append((("weight", block, name, j, sign), sign * v))
        if name.endswith("down_proj.weight"):
            print(
                f"Scanned {len(updates)} projections through block {block}", flush=True
            )
    for pos, v in enumerate(means.float()):
        if torch.isfinite(v).all() and v.norm() > 0:
            signals.append((("mean_activation", layer, "residual", pos, 1), v))
    print(f"Reading {len(signals)} directions through parent head", flush=True)
    readouts = []
    if signals:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            str(args.base), local_files_only=True, trust_remote_code=False
        )
        readouts = decode(base, tok, signals, args.head_rows)
    out = args.out or args.cache
    out.mkdir(parents=True, exist_ok=True)
    save(
        out / "readouts.csv",
        [
            "signal",
            "block",
            "parameter",
            "component_or_position",
            "sign",
            "rank",
            "token_id",
            "token",
            "score",
        ],
        readouts,
    )
    save(
        out / "weights.csv",
        ["block", "parameter", "update_norm", "relative_norm", "top4_energy_fraction"],
        updates,
    )
    print(
        f"Saved {len(updates)} weight rows and {len(readouts)} token rows in {out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
