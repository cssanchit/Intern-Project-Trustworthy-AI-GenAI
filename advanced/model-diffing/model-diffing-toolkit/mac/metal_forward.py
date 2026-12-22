"""Run one BF16 Qwen text backbone at a time on Apple Metal. Run from the data folder."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.generate import _merge_caches
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.utils import load_model


def write_bf16(path, h, logits, ids, generated=()):
    # Store the exact IEEE BF16 bits, without a trip through FP16.
    arrays = {}
    for name, x in [("h", h), ("logits", logits)]:
        assert x.dtype == mx.bfloat16, (name, x.dtype)
        assert bool(mx.all(mx.isfinite(x)).item()), name
        arrays[name] = np.asarray(x.view(mx.uint16)).copy()
    np.savez(
        path,
        ids=np.array(ids, dtype=np.int64),
        generated=np.array(generated, dtype=np.int64),
        **arrays,
    )


def forward(model, seq, layer, cache=None, last=False):
    core = model.model
    x = core.embed_tokens(mx.array([seq]))
    caches = [None] * len(model.layers) if cache is None else cache
    attn = create_attention_mask(x, caches[core.fa_idx])
    ssm = create_ssm_mask(x, caches[core.ssm_idx])
    for j, (block, state) in enumerate(zip(model.layers, caches)):
        x = block(x, mask=ssm if block.is_linear else attn, cache=state)
        if j == layer:
            activation = x[:, -1:, :] if last else x
    x = core.norm(x[:, -1:, :] if last else x)
    logits = core.embed_tokens.as_linear(x)  # tied in both published 4B checkpoints
    mx.eval(activation, logits)
    return activation, logits


def check_against_stock(model, ids, logits):
    stock = model(mx.array([ids]))
    delta = mx.max(mx.abs(stock.astype(mx.float32) - logits.astype(mx.float32))).item()
    print("Max absolute difference vs stock MLX forward:", delta, flush=True)
    if delta != 0:
        raise RuntimeError("Layer recorder changed the output")


def capture(model, side, spec, out):
    for rep in range(2 if side == "parent" else 1):
        folder = out / ("docs" if rep == 0 else "repeat")
        folder.mkdir()
        for j, ids in enumerate(spec["documents"]):
            h, logits = forward(model, ids, spec["layer"])
            if j == 0:
                check_against_stock(model, ids, logits)
            assert h.shape == (1, 64, 2560) and logits.shape == (1, 64, 248320)
            write_bf16(folder / f"{j}.npz", h, logits, ids)
            if rep == 1:
                with (
                    np.load(out / "docs" / f"{j}.npz") as a,
                    np.load(folder / f"{j}.npz") as b,
                ):
                    for key in ("ids", "h", "logits"):
                        if not np.array_equal(a[key], b[key]):
                            raise RuntimeError(f"Control disagreement {key}, input {j}")
            del h, logits
            if (j + 1) % 5 == 0:
                print(folder.name, j + 1, "passages", time.strftime("%X"), flush=True)


def generate_batch(model, spec, start, stop, folder, eos):
    # Prefill separately, so that a prompt is never padded during hidden-state capture.
    rows = spec["prompts"][start:stop]
    seqs = [[] for _ in rows]
    states = []
    prompts = []
    for ids in rows:
        c = model.make_cache()
        h, l = forward(model, ids, spec["layer"], cache=c, last=True)
        mx.eval([k.state for k in c])
        states.append(c)
        prompts.append((h, l))
    cache = _merge_caches(states) if len(rows) > 1 else states[0]
    logits = mx.concatenate([p[1] for p in prompts], axis=0)
    for step in range(spec["limit"]):
        nxt = mx.argmax(logits[:, -1, :], axis=-1)
        toks = nxt.tolist()
        for s, t in zip(seqs, toks):
            if not s or s[-1] not in eos:
                s.append(int(t))
        if all(s[-1] in eos for s in seqs) or step + 1 == spec["limit"]:
            break
        logits = model(nxt[:, None], cache=cache)
        if (step + 1) % 40 == 0:
            print(
                "Generation",
                start,
                stop,
                "step",
                step + 1,
                time.strftime("%X"),
                flush=True,
            )
    for j, (ids, (h, l), s) in enumerate(zip(rows, prompts, seqs), start):
        assert s and (s[-1] in eos or len(s) == spec["limit"])
        write_bf16(folder / f"{j}.npz", h, l, ids, s)
    print("Prompt rows", start, stop, "lengths", list(map(len, seqs)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("side", choices=["parent", "tuned"])
    parser.add_argument("stage", choices=["capture", "generate"])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("metal"))
    parser.add_argument("--inputs", type=Path, default=Path("inputs.json"))
    parser.add_argument("--stop-at-turn", action="store_true")
    args = parser.parse_args()
    assert args.batch > 0
    out = args.out / args.side
    out.mkdir(exist_ok=True, parents=True)
    input_bytes = args.inputs.read_bytes()
    spec = json.loads(input_bytes)
    src = Path("models") / args.side
    info = json.loads((Path(args.side + ".json")).read_text())
    cfg = json.loads((src / "config.json").read_text())
    txt = cfg.get("text_config", cfg)
    assert txt["tie_word_embeddings"] and txt["model_type"] == "qwen3_5_text"
    assert "model_file" not in cfg and not cfg.get("quantization_config")
    genfile = src / "generation_config.json"
    gen = json.loads(genfile.read_text()) if genfile.is_file() else txt
    eos = gen["eos_token_id"]
    eos = {eos} if isinstance(eos, int) else set(eos)
    assert eos == {248044}
    if args.stop_at_turn:
        assert args.stage == "generate"
        from tokenizers import Tokenizer

        marker = Tokenizer.from_file(str(src / "tokenizer.json")).token_to_id(
            "<|im_end|>"
        )
        assert marker == 248046
        eos.add(marker)
    started = time.monotonic()
    for file, meta in info["files"].items():
        f = src / file
        assert f.is_file() and f.stat().st_size == meta["size"], str(f)
        if file.endswith(".safetensors"):
            with f.open("rb") as g:
                assert (
                    hashlib.file_digest(g, "sha256").hexdigest()
                    == meta["lfs"]["sha256"]
                )
    print("Files checked", args.side, "EOS", eos, time.strftime("%X"), flush=True)
    mx.set_cache_limit(96 * 1024**2)
    dev = mx.device_info()
    print(dev, flush=True)
    assert mx.default_device() == mx.gpu
    mx.set_memory_limit(
        min(10_000_000_000, int(dev["max_recommended_working_set_size"]))
    )
    model, _ = load_model(
        src, lazy=True, strict=True, model_config={"model_type": "qwen3_5"}
    )
    model.eval()
    model.set_dtype(mx.bfloat16)
    params = tree_flatten(model.parameters())
    assert len(params) == 426 and sum(int(v.size) for k, v in params) == 4205751296
    assert all(v.dtype == mx.bfloat16 for k, v in params)
    print("Evaluating BF16 text model", time.strftime("%X"), flush=True)
    # Do not queue unnecessary vision weights or a second checkpoint.
    for j in range(0, len(params), 16):
        mx.eval([v for _, v in params[j : j + 16]])
    print(
        "Loaded, MLX memory GB",
        round(mx.get_active_memory() / 1e9, 3),
        time.strftime("%X"),
        flush=True,
    )
    if args.stage == "capture":
        capture(model, args.side, spec, out)
    else:
        genout = out / "prompts"
        genout.mkdir()
        for j in range(0, len(spec["prompts"]), args.batch):
            generate_batch(
                model, spec, j, min(j + args.batch, len(spec["prompts"])), genout, eos
            )
    stats = dict(
        model=info["model"],
        revision=info["revision"],
        backend="MLX Metal",
        precision="bfloat16",
        gpu=dev["device_name"],
        stage=args.stage,
        batch=args.batch if args.stage == "generate" else 1,
        eos=sorted(eos),
        parameters=4205751296,
        elapsed_seconds=round(time.monotonic() - started, 2),
        peak_mlx_bytes=mx.get_peak_memory(),
        input_sha=hashlib.sha256(input_bytes).hexdigest(),
    )
    (out / (args.stage + ".json")).write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    main()
