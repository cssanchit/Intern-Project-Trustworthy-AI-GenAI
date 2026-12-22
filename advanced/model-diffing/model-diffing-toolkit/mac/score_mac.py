"""Compare real, disk-backed MLX outputs with the original toolkit's scoring functions."""

import argparse
import hashlib
import json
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
from trace_inputs import load_feature, save_rows, trace_one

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

    def __init__(self, side, source, folder="metal"):
        self.source = source
        stage = "generate" if source == "prompts" else "capture"
        root = Path(folder) / side
        metadata = json.loads((root / (stage + ".json")).read_text())
        assert metadata["input_sha"] == digest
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


def trace(single=False):
    dest = Path("first_turn" if single else "checks")
    meta = json.loads(Path("cache/manifest.json").read_text())
    uid = meta["run_id"]
    actual = [
        SavedForward(side, "prompts", "turns" if single else "metal")
        for side in ("parent", "tuned")
    ]
    ids = [torch.tensor([seq]) for seq in spec["prompts"]]
    fits = {
        n: load_feature(Path("runs") / n, m, uid)
        for n, m in [("cross", "crosscoder"), ("diff", "diff_sae")]
    }
    chosen = json.loads(Path("selected.json").read_text())
    for n, f in fits.items():
        assert chosen[n] == f["feature"]
    rows = []
    for item, x in zip(spec["items"], ids):
        row = trace_one(item, x, actual, tok, layer, spec["limit"], fits, uid)
        row["prompt_format"] = "parent_chat"
        rows.append(row)
    assert len(rows) == 12 and all(a.index == 12 for a in actual)
    save_rows(dest, rows, [meta["base"], meta["tuned"]], qwen_example=True)
    print((dest / "counts.csv").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("control", "pair", "trace", "turns"))
    action = p.parse_args().action
    if action in ("trace", "turns"):
        trace(action == "turns")
    else:
        compare(action == "control")
