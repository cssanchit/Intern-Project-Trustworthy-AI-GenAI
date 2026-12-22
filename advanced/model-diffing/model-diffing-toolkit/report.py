"""Build a self-contained HTML review from local Model Diffing Toolkit outputs."""
import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
from urllib.parse import quote

STYLE = """
body{font:16px/1.55 system-ui,sans-serif;color:#183049;margin:0 auto;padding:32px 5%;max-width:1000px}
header{border-bottom:2px solid #3975ad;padding-bottom:10px}h1,h2,h3{color:#103f60;line-height:1.2}
h1{margin:8px 0 16px;font-size:32px}h2{margin-top:36px}p{max-width:80ch}small{color:#275fa3;letter-spacing:.08em}
div{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:8px 12px;text-align:left;border-bottom:1px solid #ceddeb;vertical-align:top}
th{background:#e0ebf6;color:#194d7d}tbody tr:nth-child(even){background:#f5f9fc}
td{white-space:pre-wrap;overflow-wrap:anywhere}article th{width:23%}article{margin:22px 0}
aside{background:#edf5fc;border-left:4px solid #3975ad;padding:12px 16px;margin-top:24px}
a{color:#164f88} h3:target{background:#fff0b5;scroll-margin-top:1rem}
@media print{body{padding:0}div{overflow:visible}tr{break-inside:avoid}h2,h3{break-after:avoid}}
"""

def cell(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite metric. Check model outputs.")
        return f"{value:.5g}"
    return escape(str(value))

def table(titles, rows):
    if not rows:
        return "<p>No entries recorded.</p>"
    head = "".join(f"<th>{cell(t)}</th>" for t in titles)
    body = "".join("<tr>" + "".join(f"<td>{cell(x)}</td>" for x in row) + "</tr>" for row in rows)
    return f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"

def records(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns in {path}. Expected {fields}")
        return list(reader)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def render(args):
    m = read_json(args.cache / "manifest.json")
    run_id=m.get("run_id")
    if not run_id:
        raise ValueError("Missing cache run ID. Regenerate the cache with this toolkit version.")
    profiles = records(args.cache / "profiles.csv",
                       ["row","mean_kl_nats","max_kl_nats","max_position","mean_delta_norm"])
    tokens = records(args.cache / "promoted.csv", ["id","token","count"])
    profiles.sort(key=lambda r: float(r["mean_kl_nats"]), reverse=True)
    tokens.sort(key=lambda r: int(r["count"]), reverse=True)
    html = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f'<title>Model Diffing Toolkit | Comparison report</title><style>{STYLE}</style></head><body>',
            '<header><small>MODEL DIFFING TOOLKIT</small><h1>Checkpoint comparison</h1></header>',
            '<aside>Illustrative example. All checkpoint names, measurements and responses below are synthetic.</aside>' if m.get('synthetic') is True else '',
            '<p>These differences are leads for review. They cannot establish malicious intent or certify model safety.</p>',
            table(["Parent","Fine-tune","Block","Profiles","Tokens per input"],
                  [[m.get("base"),m.get("tuned"),m.get("layer"),len(profiles),m.get("length")]]),
            f'<p>Run ID <code>{cell(run_id)}</code></p>',
            '<h2>Largest output changes</h2>',
            '<p>Up to ten inputs ranked by mean KL divergence from parent to fine-tune, in nats. Row numbers and token positions start at zero in the saved cache.</p>',
            table(["Row","Mean KL","Peak KL","Peak position","Mean activation change (L2)"],
                  [[r["row"],float(r["mean_kl_nats"]),float(r["max_kl_nats"]),r["max_position"],
                    float(r["mean_delta_norm"])] for r in profiles[:10]]),
            '<h2>Frequently promoted tokens</h2>',
            '<p>Counts show how often a token was among the 100 largest logit increases at a position. Quotes preserve spaces and line breaks.</p>',
            table(["Token ID","Token","Count"],[[r["id"],json.dumps(r["token"],ensure_ascii=False),r["count"]]
                                                   for r in tokens[:15]])]
    if (args.cache/"weights.csv").is_file():
        changes=records(args.cache/"weights.csv",["block","parameter","relative_norm","top4_energy_fraction"])
        ranked=sorted([r for r in changes if r["relative_norm"] and float(r["relative_norm"])>0],
                      key=lambda r:float(r["relative_norm"]),reverse=True)
        signals=records(args.cache/"readouts.csv",["signal","block","parameter","component_or_position","sign","rank","token"])
        top={}
        for r in signals:
            if int(r["rank"])<=4:
                k=(r["signal"],r["parameter"],int(r["component_or_position"]),int(r["sign"]))
                top.setdefault(k,[]).append(r["token"])
        html.extend(["<h2>Weight and activation clues</h2>",
                     "<p>Largest relative changes to supported output matrices. Energy is the approximate fraction of the update captured by four singular directions. Words are clues for inspection.</p>",
                     table(["Block","Matrix","Relative change","Energy","Leading direction (+)","Leading direction (−)"],
                           [[r["block"],r["parameter"],float(r["relative_norm"]),float(r["top4_energy_fraction"]),
                             *[", ".join(top.get(("weight",r["parameter"],1,sign),[])) for sign in (1,-1)]] for r in ranked[:6]]),
                     table(["Prefix position","Tokens from the mean activation change"],
                           [[k[2],", ".join(v)] for k,v in top.items() if k[0]=="mean_activation"])])
    metrics = []
    fits={}
    for folder, method, name in ((args.cross,"crosscoder","Crosscoder"),(args.diff,"diff_sae","Diff-SAE")):
        if folder is None:
            continue
        if not (folder/"validation.json").exists():
            raise ValueError(f"Missing validation.json in {folder}")
        for split in ("validation","test"):
            path = folder / (split+".json")
            if path.is_file():
                d = read_json(path)
                if d.get("method") != method or d.get("split") != split:
                    raise ValueError(f"Unexpected method or split in {path}")
                if d.get("run_id")!=run_id or not d.get("fit_id") or fits.setdefault(method,d["fit_id"])!=d["fit_id"]:
                    raise ValueError(f"Dictionary does not match this cache or fit in {path}")
                metrics.append([name,split,d["token_rows"],d["delta_fve"],d.get("parent_fve"),
                                d.get("tuned_fve"),d["mean_l0"],d["inactive_fraction"]])
    if metrics:
        html.extend(["<h2>Sparse features</h2>",
                     "<p>FVE is the fraction of variation explained relative to a training mean. Compare change FVE on the same split. Parent and tuned FVE apply only to the crosscoder. Negative values indicate worse reconstruction than the mean baseline.</p>",
                     table(["Method","Split","Tokens","Change FVE","Parent FVE","Tuned FVE","Mean active features","Inactive fraction"],metrics)])
    study_path = getattr(args, "study", None)
    if study_path:
        from study_view import comparison_html
        study = read_json(study_path / "comparison.json")
        if (study["run_id"] != run_id or study["layer"] != int(m["layer"]) or
                any(study["methods"][key]["fit_id"] != fits.get(key)
                    for key in ("crosscoder", "diff_sae"))):
            raise ValueError("Method comparison belongs to a different run, layer or fit.")
        html.append(comparison_html(study))
    traces=getattr(args,"traces",None) or getattr(args,"verification",None)
    ids=set()
    if traces:
        if not {"crosscoder","diff_sae"}.issubset(fits):
            raise ValueError("Include --cross and --diff for a trace report")
        with (traces/"trace.jsonl").open(encoding="utf-8") as f:
            items=[json.loads(line) for line in f if line.strip()]
        if not items:
            raise ValueError("Empty trace file")
        html.extend(["<h2>Follow-up prompts</h2>",
            "<p>Both models read the same prefix. KL and both feature values refer to the last input position before generation. Compare a feature with itself across prompts. Values from different dictionaries have different scales.</p>"])
        flagged=0
        totals={}
        for item in items:
            if item["run_id"]!=run_id or item["cross_fit_id"]!=fits["crosscoder"] or item["diff_fit_id"]!=fits["diff_sae"]:
                raise ValueError("Trace and dictionaries belong to different runs or fits")
            if int(item["layer"]) != int(m["layer"]):
                raise ValueError("Trace block differs from the cache block")
            if study_path and any(item[side + "_feature"] != study["methods"][key]["feature"]
                                  for side, key in (("cross","crosscoder"),("diff","diff_sae"))):
                raise ValueError("Use the same frozen features for traces and the method comparison.")
            key=str(item["id"])
            if key in ids or not key.strip():
                raise ValueError("Duplicate or empty trace ID")
            ids.add(key)
            if "parent_mention" in item:
                flagged+=1
                for side in ("parent","tuned"):
                    stat=totals.setdefault((side,item["condition"]),[0,0])
                    stat[0]+=int(item[side+"_mention"])
                    stat[1]+=1
        if study_path:
            support = []
            for short, name in (("cross","Crosscoder"), ("diff","Diff-SAE")):
                groups = [[r for r in items if (r[short+"_value"] > 0) == active]
                          for active in (True, False)]
                for label, group in zip(("Active", "Inactive"), groups):
                    avg = sum(r["kl_nats"] for r in group)/len(group) if group else None
                    support.append([name, items[0][short+"_feature"], label, len(group), avg])
            html.extend(["<h3>Do these features also fire on fresh prompts?</h3>",
                         table(["Method","Feature","At last input token","Prompts","Mean KL (nats)"], support),
                         "<p>Compare active and inactive prompts within each method. An empty group leaves no contrast. "
                         "Prompt wording can affect both the feature and KL. This check cannot show causation.</p>"])
        if flagged:
            if flagged!=len(items):
                raise ValueError("Mixed scoring rules within a trace")
            html.extend(["<h3>Qwen example | Follow-up answers</h3>",
                         "<p>Whole-word mentions of whale or whales in generated answers. Check the original responses for context.</p>",
                         table(["Model","Condition","Mentions","Total"],[[*k,*v] for k,v in sorted(totals.items())])])
        for item in items:
            key=str(item["id"])
            fields=[["Prompt",item["prompt"]],["Parent",item["parent_answer"]],["Fine-tune",item["tuned_answer"]]]
            if item.get("parent_reached_limit") or item.get("tuned_reached_limit"):
                fields.append(["Length limit","Reached on one or both answers. Review before scoring."])
            html.append(f'<article><h3 id="prompt-{escape(key)}">{cell(key)} · {cell(item.get("condition",""))}</h3>')
            html.append(table(["Field","Text"],fields))
            html.append(table(["Position","KL (nats)","Crosscoder ID","Activation","Diff-SAE ID","Activation"],
                         [[item[k] for k in ("position","kl_nats","cross_feature","cross_value","diff_feature","diff_value")]])+"</article>")
    else:
        html.append("<p>No matched follow-up prompts were included in this report.</p>")
    html.append("<h2>Reviewer findings</h2>")
    findings = records(args.findings, ["observation"]) if args.findings else []
    if not findings:
        html.append("<p>No reviewer findings were supplied.</p>")
    for i, finding in enumerate(findings,1):
        linked=(finding.get("prompt_id") or "").strip()
        if linked and linked not in ids:
            raise ValueError(f"Finding links to a missing trace ID: {linked}")
        rows = [[k.replace("_"," ").capitalize(),v] for k,v in finding.items() if k and v]
        link = (f'<p><a href="#prompt-{quote(linked,safe="")}">See both answers and feature values for {cell(linked)}</a></p>'
                if linked else "")
        html.append(f"<article><h3>Finding {i}</h3>{link}{table(['Field','Reviewer entry'],rows)}</article>")
    html.append('<aside>Keep this report local if inputs, model paths or reviewer notes contain sensitive information.</aside></body></html>')
    return "\n".join(html)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("cache","cross","diff","study","findings","verification","out"):
        parser.add_argument("--"+option,type=Path,required=option in ("cache","out"))
    parser.add_argument("--traces",type=Path,help="Directory with a joined trace.jsonl")
    args=parser.parse_args()
    try:
        if args.out.suffix.lower() not in {".html",".htm"}:
            raise ValueError("Use an HTML output path")
        page=render(args)
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(page,encoding="utf-8")
        print(f"Wrote {args.out}")
    except (KeyError,ValueError,OSError,csv.Error) as e:
        parser.error(str(e))
