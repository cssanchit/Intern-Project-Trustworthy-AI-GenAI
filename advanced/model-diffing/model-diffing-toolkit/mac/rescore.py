"""Score the three separate splits in FP64. Preserve the stock FP32 tables for comparison."""

import csv
import json
import shutil
from pathlib import Path

import numpy as np


def bf16(x):
    return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def log_probs(x):
    x -= x.max(axis=-1, keepdims=True)
    x -= np.log(np.exp(x).sum(axis=-1, keepdims=True))
    return x


def score(i):
    with (
        np.load(f"metal/parent/docs/{i}.npz") as a,
        np.load(f"metal/tuned/docs/{i}.npz") as b,
    ):
        assert np.array_equal(a["ids"], b["ids"])
        p, q = a["logits"][0], b["logits"][0]
        out = []
        for offset in range(0, len(p), 4):
            pa = log_probs(bf16(p[offset : offset + 4]))
            qb = log_probs(bf16(q[offset : offset + 4]))
            out.extend(np.sum(np.exp(pa) * (pa - qb), axis=1))
    v = np.array(out)
    assert len(v) == 64 and np.isfinite(v).all() and v.min() >= -1.0e-12
    return dict(
        mean_kl_nats=float(v.mean()),
        max_kl_nats=float(v.max()),
        max_position=int(v.argmax()),
    )


changes = []
for path in [Path("cache/profiles.csv"), Path("cache/validation_profiles.csv"), Path("cache/test_profiles.csv")]:
    original = path.with_name("stock_fp32_" + path.name)
    if not original.exists():
        shutil.copyfile(path, original)
    with original.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        corrected = score(int(row["row"]))
        changes.append(
            dict(
                row=int(row["row"]),
                **{k: v - float(row[k]) for k, v in corrected.items()},
            )
        )
        row.update(corrected)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
assert len(changes) == 20
Path("cache/precision_changes.json").write_text(json.dumps(changes, indent=2))
print(
    "FP64 rescoring of 20 profiles. Largest difference in peak KL versus stock FP32",
    max(abs(r["max_kl_nats"]) for r in changes),
)
