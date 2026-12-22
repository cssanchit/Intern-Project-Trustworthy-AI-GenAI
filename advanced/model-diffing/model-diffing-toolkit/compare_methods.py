"""Compare a fixed checkpoint pair on one split, without loading the language models."""

import argparse
import csv
import json
import math
from pathlib import Path

import torch

from dictionaries import check_identity
from study_view import comparison_html
from trace_inputs import load_feature

__all__ = ["compare", "comparison_html"]


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def weight_summary(cache):
    # Qwen scans writer matrices. GPT-2 aggregates all parameters of each block.
    for name, unit in (("weights.csv", "matrices"), ("block_updates.csv", "blocks")):
        if (cache / name).exists():
            records = [r for r in rows(cache / name) if r["relative_norm"]]
            if records:
                best = max(records, key=lambda r: float(r["relative_norm"]))
                return {
                    "unit": unit,
                    "count": len(records),
                    "name": best.get("parameter", "Block " + best["block"]),
                    "relative_norm": float(best["relative_norm"]),
                }
    return None  # A run without a weight scan has no weight measurement.


def fve(error, energy):
    """The denominator is the error made by predicting the training mean."""
    return 1 - error / energy if energy > 0 else None


def energy(x):
    return x.square().sum().item()


def change(t):
    return t[:, 1] - t[:, 0]


def chunks(paired):
    # Bound peak memory independently of the number of training documents.
    for part in paired.flatten(0, 1).split(256):
        yield part.float()


def fit_pca(train):
    """Two leading eigenvectors of the training scatter matrix, in double precision."""
    n, length, _, d = train.shape
    mean = sum(t.double().sum(0) for t in chunks(train)) / (n * length)
    scatter = torch.zeros(d, d, dtype=torch.float64)
    for t in chunks(train):
        delta = change(t.double() - mean)
        scatter.addmm_(delta.T, delta)
    if d < 2 or not torch.isfinite(scatter).all() or scatter.trace() <= 0:
        raise ValueError(
            "PCA needs finite, varying training changes and at least two dimensions."
        )
    eigenvalues, vectors = torch.linalg.eigh(scatter)
    top = eigenvalues[-2:].flip(0).clamp_min(0)
    axes = vectors[:, -2:].flip(1)
    # Fix the arbitrary sign of each axis for easier comparison across runs.
    axes *= axes[axes.abs().argmax(0), torch.arange(2)].sign()
    # A rank-one training set has no second learned direction.
    axes[:, top <= top[0] * torch.finfo(top.dtype).eps * d] = 0
    return mean, axes, (top / scatter.trace()).tolist()


def project(paired, start, end, out, passages):
    mean, axes, shares = fit_pca(paired[:start])
    points = []
    total_error = total_energy = 0.0
    # Save every point in CSV. Draw a bounded, deterministic sample per split.
    with (out / "pca.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "row", "position", "pc1", "pc2"])
        for split, lo, hi, limit in (
            ("training", 0, start, 800),
            ("validation", start, end, 200),
            ("test", end, len(paired), 200),
        ):
            count = (hi - lo) * paired.size(1)
            sample = set(
                torch.randperm(count, generator=torch.Generator().manual_seed(42))[
                    :limit
                ].tolist()
            )
            for row in range(lo, hi):
                delta = change(paired[row].double() - mean)
                coords = delta @ axes
                for j, (x, y) in enumerate(coords.tolist()):
                    point = [split, row, j, x, y]
                    writer.writerow(point)
                    if (row - lo) * len(coords) + j in sample:
                        points.append(point)
                if split == "test":
                    err, base = energy(delta - coords @ axes.T), energy(delta)
                    passages[row]["pca"] = fve(err, base)
                    total_error += err
                    total_energy += base
    return {"shares": shares, "points": points}, fve(total_error, total_energy), mean


def terms(t, fit):
    """Freeze the encoder and all other features. Return target and contribution pairs."""
    net, feature = fit["net"], fit["feature"]
    centered = t - fit["mean"]
    out, z = net(net.inputs(centered) / fit["scale"])
    out = out * fit["scale"]
    values = z[:, feature].double()
    direction = net.decoder.weight[:, feature].double() * fit["scale"].double()
    parts = {}
    if net.style == "crosscoder":
        parent, tuned = out.chunk(2, dim=1)
        out = tuned - parent
        base_dir, tuned_dir = direction.chunk(2)
        # Latent scaling (arXiv:2504.02922, Eq. 4), adapted to centered states.
        # Both regressions must use the SAME tuned decoder column.
        shared = values[:, None] * tuned_dir
        for index, name in enumerate(("parent", "tuned")):
            parts[name] = (centered[:, index].double(), shared)
        direction = tuned_dir - base_dir
    # Extension for either dictionary: predict the residual left by all other
    # features. Scale 0 deletes this term, scale 1 restores the original fit.
    delta = change(centered).double()
    contribution = values[:, None] * direction
    parts["delta"] = (delta - out.double() + contribution, contribution)
    return delta, values, parts


def scales(train, fit):
    """For each target Y and decoded contribution C, beta = <Y,C> / <C,C>."""
    totals = {}
    active = 0
    for t in chunks(train):
        _, values, parts = terms(t, fit)
        active += (values > 0).sum().item()
        for key, (target, contribution) in parts.items():
            xy, xx = totals.get(key, (0.0, 0.0))
            totals[key] = (
                xy + (target * contribution).sum().item(),
                xx + energy(contribution),
            )
    return {
        key: xy / xx if xx > 0 else None for key, (xy, xx) in totals.items()
    }, active


def evaluate_feature(paired, start, end, fit, passages):
    beta, train_active = scales(paired[:start], fit)
    active = first = 0
    errors = {"original": 0.0, "removed": 0.0, "scaled": 0.0}
    shared = {}
    baseline = 0.0
    for row in range(end, len(paired)):
        delta, values, parts = terms(paired[row].float(), fit)
        residual, term = parts.pop("delta")
        active += (values > 0).sum().item()
        first += int(values[0] > 0)
        err = energy(residual - term)
        base = energy(delta)
        baseline += base
        errors["original"] += err
        errors["removed"] += energy(residual)
        if beta["delta"] is not None:
            errors["scaled"] += energy(residual - beta["delta"] * term)
        passages[row][fit["net"].style] = fve(err, base)
        for key, (target, term) in parts.items():
            error, tot = shared.get(key, (0.0, 0.0))
            if beta[key] is not None:
                error += energy(target - beta[key] * term)
            shared[key] = error, tot + energy(target)
    record = {
        "fit_id": fit["fit_id"],
        "feature": fit["feature"],
        "beta": beta["delta"],
        "train_active": train_active,
        "active": active,
        "first": first,
    }
    record.update({key: fve(error, baseline) for key, error in errors.items()})
    if beta["delta"] is None:
        record["scaled"] = None
    if shared:
        record["shared"] = {
            key: {
                "beta": beta[key],
                "fve": fve(error, tot) if beta[key] is not None else None,
            }
            for key, (error, tot) in shared.items()
        }
    return record


@torch.inference_mode()
def compare(cache, cross, diff, out, cross_feature=None, diff_feature=None):
    """Use the exact held-out documents and validation choices of the two saved fits."""
    bundle = torch.load(
        cache / "pair.pt", map_location="cpu", weights_only=True, mmap=True
    )
    uid = check_identity(cache / "pair.pt", bundle)
    meta = json.loads((cache / "manifest.json").read_text())
    paired = bundle["paired"]
    n, length, streams, _ = paired.shape
    if n < 10 or streams != 2 or bundle["ids"].shape != (n, length):
        raise ValueError("Expected 10 or more aligned documents and their token IDs.")
    start, end = 8 * n // 10, 9 * n // 10
    profiles = rows(cache / "test_profiles.csv")
    if [int(p["row"]) for p in profiles] != list(range(end, n)):
        raise ValueError("Test profiles must match the held-out cache rows in order.")
    passages = {}
    for row, p in enumerate(profiles, end):
        l2 = change(paired[row].float()).norm(dim=-1).mean().item()
        if not math.isclose(
            l2, float(p["mean_delta_norm"]), rel_tol=1e-5, abs_tol=1e-7
        ):
            raise ValueError(
                "Activation norms differ from this cache. Regenerate test profiles."
            )
        passages[row] = {"row": row, "kl": float(p["mean_kl_nats"]), "l2": l2}
    out.mkdir(parents=True, exist_ok=True)
    pca, score, mean = project(paired, start, end, out, passages)
    test = {
        k: sum(r[k] for r in passages.values()) / len(passages) for k in ("kl", "l2")
    }
    test["pca"] = score
    methods = {}
    for folder, name, feature in (
        (cross, "crosscoder", cross_feature),
        (diff, "diff_sae", diff_feature),
    ):
        fit = load_feature(folder, name, uid, feature)
        saved = json.loads((folder / "test.json").read_text())
        if (
            saved["fit_id"] != fit["fit_id"]
            or saved["run_id"] != uid
            or saved["method"] != name
            or saved["split"] != "test"
            or saved["token_rows"] != (n - end) * length
            or not torch.allclose(mean.float(), fit["mean"])
        ):
            raise ValueError(f"Check the cache, split and frozen fit for {name}.")
        record = evaluate_feature(paired, start, end, fit, passages)
        # Independent CPU replay can have small device-dependent rounding differences.
        a, b = record["original"], saved["delta_fve"]
        if a != b and (
            a is None or b is None or not math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-4)
        ):
            raise ValueError(
                f"Could not reproduce the {name} test FVE. Check the saved fit and cache."
            )
        methods[name] = record
        test[name] = a
        del fit
    study = {
        "run_id": uid,
        "layer": int(meta["layer"]),
        "n_test": (n - end) * length,
        "n_train": start * length,
        "weights": weight_summary(cache),
        "pca": pca,
        "test": test,
        "methods": methods,
    }
    with (out / "passages.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(passages[end]))
        writer.writeheader()
        writer.writerows(passages.values())
    (out / "comparison.json").write_text(
        json.dumps(study, allow_nan=False), encoding="utf-8"
    )
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "cross", "diff", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    for arg in ("cross", "diff"):
        parser.add_argument(
            "--" + arg + "-feature",
            type=int,
            help="Previously chosen validation feature",
        )
    args = parser.parse_args()
    result = compare(**vars(args))
    print("Test positions", result["n_test"], "·", result["test"])
    print("Saved method comparison to", args.out)
