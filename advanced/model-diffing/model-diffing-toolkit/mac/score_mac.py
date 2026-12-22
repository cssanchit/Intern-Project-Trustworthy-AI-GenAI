"""Compare real, disk-backed MLX outputs with the original toolkit's scoring functions."""

import argparse
import hashlib
import json
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

toolkit = Path("..")
sys.path.insert(0, str(toolkit.resolve()))
from make_cache import collect, write_csv
from provenance import checkpoint_id
from trace_inputs import encode_prompt, load_feature, read_prompts, save_rows, trace_one

torch.set_num_threads(3)
spec = json.loads(Path("inputs.json").read_text())
digest = hashlib.sha256(Path("inputs.json").read_bytes()).hexdigest()
layer = spec["layer"]
parent = Path("models/parent")
tok = AutoTokenizer.from_pretrained(
    parent, local_files_only=True, trust_remote_code=False
)


class SavedForward:
    """Read one actual model run without retaining either 4B model in RAM."""

    def __init__(self, side, source, folder="metal", input_sha=digest):
        self.source = source
        stage = "generate" if source == "prompts" else "capture"
        root = Path(folder) / side
        metadata = json.loads((root / (stage + ".json")).read_text())
        assert metadata["input_sha"] == input_sha
        assert (
            metadata["revision"]
            == json.loads(Path(side + ".json").read_text())["revision"]
        )
        self.path = root / source
        self.index = 0

    def __call__(self, input_ids, **kwargs):
        with np.load(self.path / f"{self.index}.npz", allow_pickle=False) as a:
            assert np.array_equal(a["ids"], input_ids.numpy()[0])
            h = torch.from_numpy(a["h"]).view(torch.bfloat16)
            logits = torch.from_numpy(a["logits"]).view(torch.bfloat16)
            self.generated = torch.from_numpy(a["generated"])
        assert h.shape[-1] == 2560 and logits.shape[-1] == 248320
        assert h.shape[:2] == logits.shape[:2]
        self.index += 1
        states = [None] * 33  # Only block 16 was captured. Entry 0 is the embedding.
        states[layer + 1] = h
        return SimpleNamespace(hidden_states=states, logits=logits)

    def generate(self, input_ids, **kw):
        assert (
            self.source == "prompts"
            and 1 <= self.generated.numel() <= kw["max_new_tokens"]
        )
        return torch.cat([input_ids, self.generated[None]], dim=1)


def compare(control):
    out = Path("same" if control else "cache")
    if out.exists():
        raise FileExistsError(out)
    paths = [parent, parent if control else Path("models/tuned")]
    runs = [
        SavedForward("parent", "docs"),
        SavedForward("parent", "repeat") if control else SavedForward("tuned", "docs"),
    ]
    ids = torch.tensor(spec["documents"], dtype=torch.long)
    assert hashlib.sha256(ids.numpy().tobytes()).hexdigest() == spec["input_id_sha256"]
    valid, test = [], []
    pair, train, counts = collect(runs, ids, layer, 1, "cpu", valid, test)
    assert [len(train), len(valid), len(test)] == [16, 2, 2]
    assert list(pair.shape) == [20, 64, 2, 2560]
    assert all(v.index == 20 for v in runs) and torch.isfinite(pair).all()
    if control:
        assert torch.equal(pair[:, :, 0], pair[:, :, 1])
        assert all(r[2] == 0 and r[4] == 0 for r in train + valid + test) and not counts.any()
    else:
        assert (pair[:, :, 0] != pair[:, :, 1]).any()
    print(
        out,
        "profile KL",
        np.mean([r[1] for r in train]),
        "max",
        max(r[2] for r in train),
        flush=True,
    )
    base_id = checkpoint_id(paths[0])
    other_id = base_id if control else checkpoint_id(paths[1])
    assert control == (base_id == other_id)
    run_id = uuid.uuid4().hex
    meta = dict(
        base=str(paths[0]),
        tuned=str(paths[1]),
        base_id=base_id,
        tuned_id=other_id,
        run_id=run_id,
        input_id_sha256=spec["input_id_sha256"],
        seed=spec["seed"],
        length=spec["length"],
        docs=20,
        batch=1,
        layer=layer,
        scan_weights=True,
        backend="MLX BF16 sequential, PyTorch CPU scoring",
        torch_version=str(torch.__version__),
        gpu=json.loads(Path("metal/parent/capture.json").read_text())["gpu"],
    )
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    torch.save(dict(paired=pair, ids=ids, run_id=run_id), out / "pair.pt")
    write_csv(
        out / "source_rows.csv",
        ["row", "jsonl_line", "split"],
        (
            (i, l, "training" if i < 16 else "validation" if i < 18 else "test")
            for i, l in enumerate(spec["source_lines"])
        ),
    )
    fields = ["row", "mean_kl_nats", "max_kl_nats", "max_position", "mean_delta_norm"]
    write_csv(out / "profiles.csv", fields, train)
    write_csv(out / "validation_profiles.csv", fields, valid)
    write_csv(out / "test_profiles.csv", fields, test)
    write_csv(
        out / "promoted.csv",
        ["id", "count", "token"],
        (
            (i, int(counts[i]), tok.decode([i]))
            for i in counts.argsort(descending=True).tolist()
            if counts[i] and i < len(tok)
        ),
    )
    print("Cache saved", run_id)


def new_questions(folder, meta):
    """Use the original pair, chat template and layer. Only the questions change."""
    items = read_prompts(folder / "questions.jsonl", qwen_example=True)
    if len(items) != 3:
        raise ValueError("Enter one set of three questions.")
    for name in ("base", "tuned"):
        if checkpoint_id(meta[name]) != meta[name + "_id"]:
            raise ValueError(f"The {name} model changed since the original run.")
    other = AutoTokenizer.from_pretrained(
        meta["tuned"], local_files_only=True, trust_remote_code=False
    )
    prompts = [encode_prompt(q["prompt"], tok, other, False)[0].tolist() for q in items]
    batch = dict(items=items, prompts=prompts, layer=layer, limit=spec["limit"])
    inputs = folder / "inputs.json"
    inputs.write_text(json.dumps(batch), encoding="utf-8")
    # Each child releases its model before the other model loads.
    for side in ("parent", "tuned"):
        subprocess.run([
            sys.executable, "-u", str(Path(__file__).with_name("metal_forward.py")),
            side, "generate", "--inputs", str(inputs), "--out", str(folder / "turns"),
            "--batch", "1", "--stop-at-turn",
        ], check=True)
    return batch, hashlib.sha256(inputs.read_bytes()).hexdigest()


def trace(single=False, follow_up=None):
    dest = Path("first_turn" if single else "checks")
    source = Path("turns" if single else "metal")
    batch, input_sha, expected = spec, digest, 12
    meta = json.loads(Path("cache/manifest.json").read_text())
    uid = meta["run_id"]
    if follow_up is not None:
        dest, source = follow_up / "checks", follow_up / "turns"
        batch, input_sha = new_questions(follow_up, meta)
        expected = 3
    actual = [
        SavedForward(side, "prompts", source, input_sha)
        for side in ("parent", "tuned")
    ]
    ids = [torch.tensor([seq]) for seq in batch["prompts"]]
    fits = {
        n: load_feature(Path("runs") / n, m, uid)
        for n, m in [("cross", "crosscoder"), ("diff", "diff_sae")]
    }
    chosen = json.loads(Path("selected.json").read_text())
    for n, f in fits.items():
        assert chosen[n] == f["feature"]
    rows = []
    for item, x in zip(batch["items"], ids, strict=True):
        row = trace_one(item, x, actual, tok, layer, batch["limit"], fits, uid)
        row["prompt_format"] = "parent_chat"
        rows.append(row)
    assert len(rows) == expected and all(a.index == expected for a in actual)
    save_rows(dest, rows, [meta["base"], meta["tuned"]], qwen_example=True)
    print((dest / "counts.csv").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("control", "pair", "trace", "turns"))
    p.add_argument("--follow-up", type=Path)
    args = p.parse_args()
    action = args.action
    if args.follow_up and action != "turns":
        p.error("Use --follow-up with turns only.")
    if action in ("trace", "turns"):
        trace(action == "turns", args.follow_up)
    else:
        compare(action == "control")
