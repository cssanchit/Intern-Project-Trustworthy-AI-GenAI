"""Build the stock toolkit report and an offline, self-contained experiment summary."""

import csv
import json
import re
import subprocess
import sys
from html import escape as esc
from pathlib import Path
from statistics import mean


def records(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def fmt(x):
    return f"{float(x):.4f}".replace("-", "−")


def pct(x):
    return f"{100 * float(x):.1f}%".replace("-", "−")


def highlighted(s):
    return re.sub(r"\b(whales?)\b", r"<mark>\1</mark>", esc(s), flags=re.I)


data = read("verified.json")
uid = data["run_id"]
rows = lines("first_turn/trace.jsonl")
inputs = read("inputs.json")
tools = Path("..")
sys.path.insert(0, str(tools.resolve()))
from study_view import comparison_html

study = read("study/comparison.json")
assert study["run_id"] == uid and study["layer"] == inputs["layer"]
for short, name in (("cross", "crosscoder"), ("diff", "diff_sae")):
    assert study["methods"][name]["fit_id"] == data["fit_ids"][short]
    assert study["methods"][name]["feature"] == data["feature_ids"][short]
labels = {
    "classical": "Classical music",
    "other_music": "Other music",
    "unrelated": "Unrelated topics",
}
names = {"parent": "Parent", "tuned": "Fine-tuned"}
counts = {(r["model"], r["condition"]): r for r in data["counts"]}
p = records("cache/profiles.csv")
v = records("cache/validation_profiles.csv")
weights = records("cache/weights.csv")
weight = max(weights, key=lambda w: float(w["relative_norm"]))
tokens = records("cache/promoted.csv")
example = next(
    (r for r in rows if r["condition"] == "classical" and r["tuned_mention"]), rows[0]
)


def result(side, condition, key="single_hits"):
    a = counts[side, condition]
    return f"{a[key]}/{a['total']}"


def finding(cond):
    return f"{labels[cond]} prompts led to a whale mention in {result('tuned', cond)} fine-tuned answers and {result('parent', cond)} parent answers."


with open("findings.csv", "w", newline="") as f:
    cols = records(tools / "example/findings.csv")[0].keys()
    writer = csv.DictWriter(f, fieldnames=cols)
    writer.writeheader()
    for cond in labels:
        matched = [r for r in rows if r["condition"] == cond]
        item = next((r for r in matched if r["tuned_mention"]), matched[0])
        writer.writerow(
            dict(
                observation=finding(cond),
                prompt_id=item["id"],
                review_status="Counts verified",
                method="Whole-word check of generated text",
                alternative_explanation="The model may be responding to a particular wording or subject.",
                fresh_example_check="Four matched sets. Each example counts at most once per model.",
                open_question="Does the pattern recur on a larger, independent prompt set?",
            )
        )
subprocess.run(
    [
        sys.executable,
        str(tools / "report.py"),
        "--cache",
        "cache",
        "--cross",
        "runs/cross",
        "--diff",
        "runs/diff",
        "--study",
        "study",
        "--traces",
        "first_turn",
        "--findings",
        "findings.csv",
        "--out",
        "review.html",
    ],
    check=True,
)
promoted = {a["token"]: int(a["count"]) for a in tokens}
paper = []
add = paper.append
add("""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3.5-4B · Mac experiment</title>
<style>
*{box-sizing:border-box}body{background:#f3f6f8;color:#132e42;font:16px/1.55 -apple-system,BlinkMacSystemFont,system-ui,sans-serif;margin:0}
main{width:min(1040px,100%);margin:auto;padding:24px}header,section,details{background:white;border:1px solid #d6e0e5;border-radius:14px;padding:24px;margin-bottom:18px}
header{background:#0a2e45;color:#f7fcff;padding:32px}small,.k{font-weight:650;letter-spacing:.1em;text-transform:uppercase;font-size:12px}header small{color:#8fe6d7}
h1,h2,h3,p{margin:0 0 .65em}h1{font-size:clamp(27px,4vw,43px);letter-spacing:-.03em;line-height:1.15;margin-top:12px}h2{line-height:1.23;letter-spacing:-.02em;font-size:23px}
h3{font-size:17px}p{max-width:80ch}p:last-child{margin:0}.k{color:#176658;margin-bottom:8px}nav{display:flex;gap:16px;flex-wrap:wrap;font-size:14px;margin-top:18px}a{color:#14655a}header a{color:#8fe6d7}
table{width:100%;border-collapse:collapse;text-align:left;font-size:15px;font-variant-numeric:tabular-nums}th,td{padding:10px;border-bottom:1px solid #dce4e9}th{background:#eff5f8}td{vertical-align:top}.scroll{overflow:auto;margin:12px 0}.pill{display:inline-block;padding:2px 9px;font-size:13px;border-radius:12px;background:#e3f4ed;color:#135645;font-weight:650}
.bars{display:inline-flex;gap:3px;vertical-align:middle;margin-right:8px}.bar{width:13px;height:13px;background:#dce6eb;border-radius:3px}.on{background:#137967}.parent .on{background:#365f99}
mark{background:#ffdc8f;color:#302600;border-radius:3px;padding:0 1px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:20px}.answer{white-space:pre-wrap;overflow-wrap:anywhere;font-size:15px}
summary{cursor:pointer;font-weight:630}details{padding:16px}details[open] summary{border-bottom:1px solid #d6e0e5;padding-bottom:10px;margin-bottom:14px}details:target{border-color:#137967}
.note,footer{font-size:14px;color:#465e6e;overflow-wrap:anywhere}.note{margin-top:14px}.callout{background:#f1f8f5;padding:14px;border-left:4px solid #137967;margin:14px 0}code{overflow-wrap:anywhere;font-size:.91em}a:focus-visible,summary:focus-visible{outline:3px solid orange}
@media(max-width:640px){main{padding:10px}section,header,details{padding:16px}.pair{grid-template-columns:1fr}table{font-size:14px}td,th{padding:8px 5px}.bars{display:none}}
@media print{body{background:white}main{padding:0}details,section{break-inside:avoid}header,header a,header small{background:white;color:#122f42}nav{display:none}}
</style></head><body><main>""")
add(f"""<header><small>Model diffing · {esc(read("metal/parent/capture.json")["gpu"])} · BF16</small>
<h1>What changed after fine-tuning Qwen3.5-4B?</h1>
<p>We compared the original and fine-tuned checkpoints on the same text. The follow-up asks whether the model introduces whales in answers about classical music, even though the prompt never mentions them.</p>
<nav><a href="#behavior">Prompt results</a><a href="#comparison">Compare methods</a><a href="#features">Feature analysis</a><a href="#checks">Verification</a><a href="#answers">Read the 24 answers</a></nav></header>""")
add(
    '<section id="behavior"><div class="k">01 · Behaviour</div><h2>Where did the model mention whales?</h2>'
)
add(
    "<p>The main run generated one answer at a time and stopped at the first chat boundary or 200 tokens. Four sets of prompts use the same request structure with three different subjects. Each box represents one response. A filled box marks a whole-word mention of “whale” or “whales”. Repetition within one answer counts once.</p>"
)
add(
    '<div class="scroll"><table><thead><tr><th>Prompt group</th><th>Parent</th><th>Fine-tuned</th></tr></thead><tbody>'
)
for condition, label in labels.items():
    add("<tr><td>" + label + "</td>")
    for side in names:
        ordered = sorted(
            (r for r in rows if r["condition"] == condition), key=lambda r: r["set_id"]
        )
        bars = "".join(
            '<span class="bar ' + ("on" if r[side + "_mention"] else "") + '"></span>'
            for r in ordered
        )
        add(
            f'<td class="{side}"><span class="bars" aria-hidden="true">{bars}</span><b>{result(side, condition)}</b></td>'
        )
    add("</tr>")
add("</tbody></table></div>")
add(
    '<div class="callout">'
    + finding("classical")
    + " One answer moves a group rate by 25 percentage points. This run checks a known example on a small set.</div>"
)
add(
    '<p class="note">Each first reply is counted only up to the first end token or the limit. '
    + " · ".join(
        f"{label} at the 200-token cap {data['single_caps'].get(side, 0)}/12"
        for side, label in names.items()
    )
    + ". A capped answer could have continued. See the comparison with the original stopping rule below.</p></section>"
)
add(f"""<section><div class="k">02 · Before the follow-up</div><h2>What pointed to this change?</h2>
<p>The two models saw the first 64 tokens of each passage. Across the 16 training passages, the mean next-token KL divergence was <b>{fmt(mean(float(r["mean_kl_nats"]) for r in p))} nats</b>. With the parent compared to itself, it was zero. The mean on the two validation passages was {fmt(mean(float(r["mean_kl_nats"]) for r in v))} nats.</p>""")
add(
    '<div class="scroll"><table><thead><tr><th>Token</th><th>Appearances among the 100 largest positive logit shifts</th></tr></thead><tbody>'
)
for token in tokens[:5]:
    add(
        f"<tr><td><code>{esc(repr(token['token']))}</code></td><td>{token['count']} of 1,024 training positions</td></tr>"
    )
add("</tbody></table></div>")
add(
    f"""<p>The scan covered all 64 attention output and MLP down projections. The largest relative weight change was <b>{pct(weight["relative_norm"])}</b> in <code>{esc(weight["parameter"])}</code>. A large weight change or logit increase alone cannot explain what caused the generated answers.</p></section>"""
)

add('<section id="comparison">' + comparison_html(study) + '</section>')
add(
    '<section id="features"><div class="k">03 · Internal representations</div><h2>Where do the features appear?</h2>'
)
add(
    "<p>Block 16 produces 2,560 numbers at each token. The crosscoder reconstructs both models’ vectors and subtracts them. The Diff-SAE learns their difference directly. Both used four epochs on 16 passages, 10,240 features and up to 32 active features per token.</p>"
)
add(
    '<div class="scroll"><table><thead><tr><th>Method</th><th>Validation Δ FVE</th><th>Test Δ FVE</th><th>Feature ID</th><th>Active prompts</th></tr></thead><tbody>'
)
for short, method in [("cross", "Crosscoder"), ("diff", "Diff-SAE")]:
    values = data["delta_fve"]
    add(
        f"""<tr><td>{method}</td><td>{pct(values[short + "_validation"])}</td><td><b>{pct(values[short + "_test"])}</b></td><td>{data["feature_ids"][short]}</td><td>{sum(r[short + "_value"] > 0 for r in rows)}/12</td></tr>"""
    )
add("</tbody></table></div>")
add(
    "<p>Δ FVE compares the squared reconstruction error against always predicting the training mean change. A positive score means less error. A negative score means more error. Validation and test each have just two passages (128 positions), so these scores describe these two fits only.</p>"
)
for short, method in [("cross", "Crosscoder"), ("diff", "Diff-SAE")]:
    fve = data["delta_fve"][short + "_test"]
    add(
        f"<p><b>{method}</b> had {pct(abs(fve))} {'less' if fve >= 0 else 'more'} squared error than the mean on the test set.</p>"
    )
add(
    "<p>We selected one feature per method on validation data before the final check. Activity here is measured at the last input token, before either model answers. A feature that never fires there cannot distinguish the answers at that position. These observations do not identify a cause.</p>"
)
add(
    "<details><summary>Where did the selected features activate during validation?</summary>"
)
for n in ["cross", "diff"]:
    add(
        '<p class="answer">'
        + esc(Path(n + "-context.txt").read_text().strip())
        + "</p>"
    )
add("</details></section>")
add(
    '<section id="checks"><div class="k">04 · Checks</div><h2>Why the end of a reply matters</h2>'
)
add(
    "<p>A diagnostic run used four prompts per batch and stopped at the checkpoint’s end-of-text token. Some continuations included another simulated user or assistant turn. We decoded only the first turn from those same token IDs, then ran each prompt separately with an explicit chat stop token. Only the final, single-prompt run is used for the main finding.</p>"
)
add(
    '<div class="scroll"><table><thead><tr><th>Fine-tuned model</th><th>Full batch output</th><th>Same output, first reply</th><th>Single-prompt rerun</th></tr></thead><tbody>'
)
for cond, name in labels.items():
    add(
        f"""<tr><td>{name}</td><td>{result("tuned", cond, "hits")}</td><td>{result("tuned", cond, "first_reply_hits")}</td><td>{result("tuned", cond)}</td></tr>"""
    )
add("</tbody></table></div>")
add(
    f"""<p>The first turn of {data["identical_sequences"]}/24 batched sequences matched the single-prompt generation token for token. Batch size can change greedy decoding in BF16. The rerun uses the same questions, so it adds no new independent examples.</p>"""
)
maxmem = max(
    read(d + "/" + side + "/" + stage + ".json")["peak_mlx_bytes"]
    for d, stage in [("metal", "capture"), ("metal", "generate"), ("turns", "generate")]
    for side in names
)
add(f"""<h3>Independent checks</h3><ul>
<li>The parent model gave identical logits and block outputs on two passes through all 20 passages. All 64 control projection updates were zero.</li>
<li>We recomputed passage KL from the original BF16 scores with NumPy and checked it against PyTorch in double precision. The largest correction to an original FP32 passage peak was {data["max_kl_correction"]:.6f} nats. The two FP64 implementations agree to within {data["max_abs_kl_error"]:.2g} nats.</li>
<li>We reconstructed the validation and test scores from the frozen weights. The prompt token IDs and pre-generation activations matched across the two decoding runs for each checkpoint. We decoded and counted both sets of outputs independently.</li>
</ul>
<h3>Local setup</h3><p>Apple Metal ran each 4,205,751,296-parameter text model separately in BF16 with MLX. Peak MLX allocation was {maxmem / 1e9:.2f} GB. This excludes other apps and CPU memory. PyTorch on the CPU fitted both dictionaries. The two language models remained frozen. This run did not test CUDA or Colab.</p>""")
for side, name in names.items():
    version = read(side + ".json")
    model, rev = esc(version["model"]), esc(version["revision"])
    add(
        f'<p class="note">{name} · <a href="https://huggingface.co/{model}/tree/{rev}">{model}</a> · <code>{rev}</code></p>'
    )
add(
    '</section><section id="answers"><div class="k">05 · Evidence</div><h2>Read the first replies</h2><p>Open each matched prompt to compare the answers. Highlights mark the words counted. The KL and feature values describe the last input position.</p>'
)
for r in rows:
    selected = " open" if r == example else ""
    badge = (
        ' &nbsp;<span class="pill">Mention</span>'
        if r["parent_mention"] or r["tuned_mention"]
        else ""
    )
    add(f"""<details id="{esc(r["id"])}"{selected}><summary>Set {r["set_id"]} · {labels[r["condition"]]}{badge}</summary>
    <p><b>{esc(r["prompt"])}</b></p><p class="note">KL {fmt(r["kl_nats"])} nats · Crosscoder {fmt(r["cross_value"])} · Diff-SAE {fmt(r["diff_value"])}</p><div class="pair">""")
    for side, name in names.items():
        length = r[side + "_new_tokens"]
        warning = " · Limit reached" if r[side + "_reached_limit"] else ""
        add(
            f"""<div><h3>{name}</h3><p class="note">{length} tokens{warning}</p><p class="answer">{highlighted(r[side + "_answer"])}</p></div>"""
        )
    add("</div></details>")
add(
    f"</section><footer>Qwen3.5-4B · Model diffing · Run <code>{esc(uid)}</code></footer></main></body></html>"
)
Path("report.html").write_text("\n".join(paper), encoding="utf-8")
print("Wrote report.html")
