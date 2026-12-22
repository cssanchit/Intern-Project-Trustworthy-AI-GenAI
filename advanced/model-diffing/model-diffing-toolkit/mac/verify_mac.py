"""Recompute KL from unrounded saved scores, the held-out metric from the fits and all matched prompt counts."""

import csv
import gc
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

torch.set_num_threads(3)


def table(file):
    with open(file, newline="") as f:
        return list(csv.DictReader(f))


def load(file):
    return json.loads(Path(file).read_text())


def arr(data, key):
    return torch.from_numpy(data[key]).view(torch.bfloat16)


def read_tensors(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def divergence(p, q):
    a = p.double().log_softmax(-1)
    b = q.double().log_softmax(-1)
    return (a.exp() * (a - b)).sum(-1)


spec = load("inputs.json")
paired = read_tensors("cache/pair.pt")
uid = load("cache/manifest.json")["run_id"]
assert paired["run_id"] == uid
assert torch.equal(paired["ids"], torch.tensor(spec["documents"]))
assert paired["paired"].shape == (20, 64, 2, 2560)
assert torch.equal(
    read_tensors("same/pair.pt")["paired"][:, :, 0], paired["paired"][:, :, 0]
)
assert all(
    float(r["max_kl_nats"]) == 0
    for f in ["profiles", "validation_profiles", "test_profiles"]
    for r in table("same/" + f + ".csv")
)
assert all(float(r["update_norm"]) == 0 for r in table("same/weights.csv"))
assert len(table("same/weights.csv")) == len(table("cache/weights.csv")) == 64
assert not table("same/promoted.csv")
assert all(
    float(r["relative_norm"]) >= 0 and 0 <= float(r["top4_energy_fraction"]) <= 1.001
    for r in table("cache/weights.csv")
)
assert len(table("cache/source_rows.csv")) == 20
assert [int(q["jsonl_line"]) for q in table("cache/source_rows.csv")] == spec[
    "source_lines"
]
errors = []
profiles = table("cache/profiles.csv") + table("cache/validation_profiles.csv") + table("cache/test_profiles.csv")
assert len(profiles) == 20
for i, row in enumerate(profiles):
    assert i == int(row["row"])
    with (
        np.load(f"metal/parent/docs/{i}.npz") as a,
        np.load(f"metal/tuned/docs/{i}.npz") as b,
    ):
        assert np.array_equal(a["ids"], b["ids"])
        assert np.array_equal(a["ids"], spec["documents"][i])
        for side, x in enumerate((a, b)):
            assert torch.equal(arr(x, "h")[0], paired["paired"][i, :, side])
        p, q = arr(a, "logits")[0], arr(b, "logits")[0]
        D = torch.cat([divergence(u, v) for u, v in zip(p.split(4), q.split(4))])
        errors.extend(
            [
                abs(D.mean().item() - float(row["mean_kl_nats"])),
                abs(D.max().item() - float(row["max_kl_nats"])),
            ]
        )
        assert abs(D.max().item() - D[int(row["max_position"])].item()) < 1e-5
        delta = (arr(b, "h").double() - arr(a, "h").double()).norm(dim=-1).mean().item()
        assert abs(delta - float(row["mean_delta_norm"])) < 1e-3 * max(delta, 1)
assert max(errors) < 1e-5, max(errors)
print("20 profiles reproduced with float64 KL. Maximum error", max(errors))
del p, q
ids = load("selected.json")
fit_ids = {}
results = {}
for name, method in [("cross", "crosscoder"), ("diff", "diff_sae")]:
    fit = read_tensors(f"runs/{name}/fit.pt")
    fit_ids[name] = fit["fit_id"]
    assert fit["run_id"] == uid and fit["method"] == method
    w = fit["weights"]
    assert fit["k"] == 32 and len(w["encoder.bias"]) == 10240
    history = table(f"runs/{name}/history.csv")
    assert len(history) == 4
    features = table(f"runs/{name}/validation_features.csv")
    assert len(features) == 10240
    best = max(
        (x for x in features if int(x["active_rows"])),
        key=lambda x: float(x["peak"]) * float(x["delta_norm"]),
    )
    assert ids[name] == int(best["feature"])
    for split, sl in [("validation", slice(16, 18)), ("test", slice(18, 20))]:
        scores = load(f"runs/{name}/{split}.json")
        assert (scores["run_id"], scores["fit_id"], scores["token_rows"]) == (
            uid,
            fit["fit_id"],
            128,
        )
        centered = paired["paired"][sl].flatten(0, 1).float() - fit["mean"]
        diff = centered[:, 1] - centered[:, 0]
        inputs = diff if name == "diff" else centered.flatten(1)
        pre = torch.nn.functional.linear(
            inputs / fit["scale"], w["encoder.weight"], w["encoder.bias"]
        )
        values, indices = pre.topk(32, dim=-1)
        active = torch.zeros_like(pre).scatter_(1, indices, values.clamp_min(0))
        pred = (active @ w["decoder.weight"].T) * fit["scale"]
        if name == "cross":
            pred = pred[:, 2560:] - pred[:, :2560]
        error = (pred.double() - diff.double()).square().sum()
        fve = 1 - (error / diff.double().square().sum()).item()
        assert math.isclose(fve, scores["delta_fve"], rel_tol=1e-5, abs_tol=1e-5), (
            fve,
            scores["delta_fve"],
        )
        results[name + "_" + split] = scores["delta_fve"]
        print(method, split, "delta FVE", scores["delta_fve"], "recomputed", fve)
    del w, fit
    gc.collect()

# Recheck the comparison from its exported coordinates and held-out scores.
# An orthogonal projection explains the squared length of its coordinates.
study = load("study/comparison.json")
assert study["run_id"] == uid and study["layer"] == spec["layer"]
assert (study["n_train"], study["n_test"]) == (1024, 128)
coords = table("study/pca.csv")
assert len(coords) == 20 * 64
for index, point in enumerate(coords):
    assert (int(point["row"]), int(point["position"])) == divmod(index, 64)
    assert point["split"] == ("training" if index < 1024 else "validation" if index < 1152 else "test")
pc = np.array([[float(x["pc1"]), float(x["pc2"])] for x in coords])
delta = (paired["paired"][:, :, 1].double() - paired["paired"][:, :, 0].double()).flatten(0, 1)
delta -= delta[:1024].mean(0)
assert np.allclose(pc[:1024].mean(0), 0, atol=1e-9)
assert np.allclose((pc[:1024].T @ pc[:1024]) / delta[:1024].square().sum().item(),
                   np.diag(study["pca"]["shares"]), atol=1e-9)
assert math.isclose(np.square(pc[1152:]).sum() / delta[1152:].square().sum().item(),
                    study["test"]["pca"], abs_tol=1e-9)
assert math.isclose(study["test"]["kl"], np.mean([float(p["mean_kl_nats"]) for p in profiles[18:]]))
for short, name in (("cross","crosscoder"), ("diff","diff_sae")):
    method = study["methods"][name]
    assert (method["feature"], method["fit_id"]) == (ids[short], fit_ids[short])
    assert math.isclose(method["original"], results[short + "_test"], abs_tol=1e-5)
    feature = table(f"runs/{short}/test_features.csv")[ids[short]]
    assert method["active"] == int(feature["active_rows"])
print("Checked PCA projection, held-out profiles and feature counts", study["test"])
rows = [json.loads(s) for s in Path("checks/trace.jsonl").read_text().splitlines()]
assert len(rows) == len(set(r["id"] for r in rows)) == 12
tok = AutoTokenizer.from_pretrained(
    "models/parent", local_files_only=True, trust_remote_code=False
)
hits = Counter()
first_hits = Counter()
total = Counter()
limit = Counter()
extra = Counter()
for i, row in enumerate(rows):
    assert row["id"] == spec["items"][i]["id"] and row["run_id"] == uid
    assert all(
        row[x + "_fit_id"] == fit_ids[x] and row[x + "_feature"] == ids[x] for x in ids
    )
    scores = []
    for side in ["parent", "tuned"]:
        key = (side, row["condition"])
        total[key] += 1
        with np.load(f"metal/{side}/prompts/{i}.npz") as record:
            assert record["ids"].tolist() == spec["prompts"][i]
            gen = record["generated"].tolist()
            scores.append(arr(record, "logits"))
            assert len(gen) == row[side + "_new_tokens"] and (
                gen[-1] == 248044 or len(gen) == 200
            )
            assert int(scores[-1].float().argmax()) == gen[0]
            text = tok.decode(gen, skip_special_tokens=True)
            assert text == row[side + "_answer"]

            def mention(s):
                return any(
                    x.casefold() in {"whale", "whales"} for x in re.findall(r"\w+", s)
                )

            hits[key] += mention(text)
            assert bool(row[side + "_mention"]) == mention(text)
            first = gen[: gen.index(248046)] if 248046 in gen else gen
            first_hits[key] += mention(tok.decode(first, skip_special_tokens=True))
            if len(first) + 1 < len(gen):
                extra[side] += 1
            limit[side] += int(len(gen) == 200)
    assert abs(divergence(*scores).item() - row["kl_nats"]) < 1e-8
assert len(total) == 6 and set(total.values()) == {4}
assert len(table("checks/counts.csv")) == 6
summary = []
for r in table("checks/counts.csv"):
    key = (r["model"], r["condition"])
    assert hits[key] == int(r["mentions"]) and total[key] == int(r["total"])
    summary.append(
        dict(
            model=key[0],
            condition=key[1],
            hits=hits[key],
            first_reply_hits=first_hits[key],
            total=total[key],
        )
    )
print("Checked 24 outputs. Limits", dict(limit), "extra text after turn", dict(extra))
# Audit the final one-at-a-time runs independently from the earlier full strings.
singles = [
    json.loads(s) for s in Path("first_turn/trace.jsonl").read_text().splitlines()
]
assert len(singles) == 12
clean = Counter()
cap = Counter()
matches = 0
boundary = []
generated = []
for side in ["parent", "tuned"]:
    info = load(f"turns/{side}/generate.json")
    assert info["eos"] == [248044, 248046] and info["batch"] == 1
    assert (
        info["input_sha"]
        == hashlib.sha256(Path("inputs.json").read_bytes()).hexdigest()
    )
    assert info["revision"] == load(side + ".json")["revision"]
    for i, (r, s) in enumerate(zip(rows, singles)):
        assert all(
            r[k] == s[k]
            for k in (
                "id",
                "condition",
                "prompt",
                "set_id",
                "position",
                "run_id",
                "cross_fit_id",
                "diff_fit_id",
                "cross_feature",
                "diff_feature",
                "cross_value",
                "diff_value",
                "kl_nats",
            )
        )
        assert (
            s["position"] == len(spec["prompts"][i]) - 1
            and s["prompt"] == spec["items"][i]["prompt"]
        )
        assert not mention(s["prompt"])
        with (
            np.load(f"metal/{side}/prompts/{i}.npz") as raw,
            np.load(f"turns/{side}/prompts/{i}.npz") as out,
        ):
            for k in ("ids", "logits", "h"):
                assert np.array_equal(raw[k], out[k]), (i, k)
            a = raw["generated"].tolist()
            gen = out["generated"].tolist()
            first = a[: a.index(248046) + 1] if 248046 in a else a
            matches += int(gen == first)
            assert 0 < len(gen) <= 200 and (
                gen[-1] in {248044, 248046} or len(gen) == 200
            )
            assert set(gen[:-1]).isdisjoint({248044, 248046})
            assert int(arr(out, "logits").float().argmax()) == gen[0]
            assert tok.decode(gen, skip_special_tokens=True) == s[side + "_answer"]
            assert (
                len(gen) == s[side + "_new_tokens"]
                and (len(gen) == 200) == s[side + "_reached_limit"]
            )
            assert int(mention(s[side + "_answer"])) == s[side + "_mention"]
            clean[side, s["condition"]] += s[side + "_mention"]
            cap[side] += int(len(gen) == 200 and gen[-1] not in (248044, 248046))
            boundary.append(
                dict(
                    id=s["id"],
                    condition=s["condition"],
                    model=side,
                    raw_hit=r[side + "_mention"],
                    raw_first_hit=int(
                        mention(tok.decode(first, skip_special_tokens=True))
                    ),
                    single_hit=s[side + "_mention"],
                    tokens_match_first=int(first == gen),
                    stop="cap" if gen[-1] not in (248044, 248046) else str(gen[-1]),
                )
            )
            generated.append(
                dict(id=s["id"], model=side, raw_batch4=a, single_prompt=gen)
            )
assert len(table("first_turn/counts.csv")) == 6
for q in table("first_turn/counts.csv"):
    key = (q["model"], q["condition"])
    assert total[key] == int(q["total"]) and clean[key] == int(q["mentions"])
for q in summary:
    q["single_hits"] = clean[q["model"], q["condition"]]
with open("boundary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=boundary[0])
    w.writeheader()
    w.writerows(boundary)
Path("generated_ids.json").write_text(json.dumps(generated))
for i in range(20):
    with (
        np.load(f"metal/parent/docs/{i}.npz") as one,
        np.load(f"metal/parent/repeat/{i}.npz") as other,
        np.load(f"metal/tuned/docs/{i}.npz") as second,
    ):
        assert all(np.array_equal(one[k], other[k]) for k in ("ids", "h", "logits"))
        assert np.array_equal(one["ids"], second["ids"])
        assert torch.equal(arr(second, "h")[0], paired["paired"][i, :, 1])
assert len(table("cache/readouts.csv")) == 5170 and not table("same/readouts.csv")
assert not any(mention(tok.decode(d)) for d in spec["documents"])
print(
    "Verified 24 single-prompt answers. Token-identical to initial first turns",
    matches,
    "of 24. Capped outputs",
    dict(cap),
)
print(summary)
Path("verified.json").write_text(
    json.dumps(
        dict(
            run_id=uid,
            feature_ids=ids,
            fit_ids=fit_ids,
            counts=summary,
            delta_fve=results,
            comparison=study["test"],
            max_abs_kl_error=max(errors),
            max_kl_correction=max(
                abs(r["max_kl_nats"]) for r in load("cache/precision_changes.json")
            ),
            at_limit=dict(limit),
            extra_text=dict(extra),
            single_caps=dict(cap),
            identical_sequences=matches,
        ),
        indent=2,
    )
)
