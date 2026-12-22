"""Compare outputs and frozen features on the same fresh prompts, one row per input."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import torch
from dictionaries import Dictionary


def read_prompts(path, qwen_example=False):
    if qwen_example:
        from verify_example import load_prompts
        prompts = load_prompts(path)
    else:
        with path.open(encoding="utf-8") as f:
            prompts = [json.loads(line) for line in f if line.strip()]
    if not prompts:
        raise ValueError("Supply at least one prompt")
    result, seen = [], set()
    for item in prompts:
        prompt = item["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Each prompt must be nonempty text")
        default_id = "p-" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        key = str(item.get("id", default_id)).strip()
        if not key or key in seen or item.get("id", key) is None:
            raise ValueError("Use a unique, nonempty id for every prompt")
        seen.add(key)
        result.append(dict(id=key, set_id=item.get("set_id"), condition=item.get("condition", ""), prompt=prompt))
    return result


def load_feature(folder, method, run_id, feature=None):
    """Choose once from validation data, never from the incoming evaluation prompts."""
    fit = torch.load(folder/"fit.pt", map_location="cpu", weights_only=True)
    if not fit.get("fit_id") or fit.get("run_id") != run_id or fit["method"] != method:
        raise ValueError(f"Wrong run or method in {folder}/fit.pt. Use the matching frozen fit.")
    if feature is None:
        with (folder/"validation_features.csv").open(newline="", encoding="utf-8") as f:
            active = (r for r in csv.DictReader(f) if int(r["active_rows"]) > 0)
            best = max(active, key=lambda r: float(r["peak"])*float(r["delta_norm"]), default=None)
        if best is None:
            raise ValueError(f"No active validation feature in {folder}")
        feature = int(best["feature"])
    width = fit["weights"]["encoder.weight"].shape[0]
    if not 0 <= feature < width:
        raise ValueError(f"Feature ID for {method} must be in [0, {width-1}]")
    net = Dictionary(fit["mean"].shape[-1], width, fit["k"], method)
    net.load_state_dict(fit["weights"])
    net.eval().requires_grad_(False)
    if not torch.isfinite(fit["scale"]).all() or fit["scale"].item() <= 0:
        raise ValueError("Invalid training scale")
    return dict(net=net, feature=feature, fit_id=fit["fit_id"], mean=fit["mean"], scale=fit["scale"])


def encode_prompt(prompt, parent, tuned, plain):
    text = prompt if plain else parent.apply_chat_template(
        [{"role":"user","content":prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = parent(text, add_special_tokens=False)["input_ids"]
    if not ids or ids != tuned(text, add_special_tokens=False)["input_ids"]:
        raise ValueError("Empty or mismatched tokenization on a trace prompt")
    return torch.tensor([ids], dtype=torch.long)


@torch.inference_mode()
def predict(model, tok, ids, layer, limit, qwen_example=False):
    # Reuse exactly this prefix for both the hidden state and generation.
    mask = torch.ones_like(ids)
    out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                return_dict=True, use_cache=False)
    if not 0 <= layer < len(out.hidden_states)-2:
        raise ValueError("Expected a non-final block from the fitting run")
    hidden = out.hidden_states[layer+1][0, -1].float().cpu()
    logits = out.logits[0, -1].cpu().double()
    del out
    options = {}
    if qwen_example:
        from verify_example import qwen_stop_ids
        options["eos_token_id"] = qwen_stop_ids(model, tok)
    answer = model.generate(input_ids=ids, attention_mask=mask, do_sample=False,
                            num_beams=1, max_new_tokens=limit, **options)
    generated = answer[0,ids.shape[1]:]
    return hidden, logits, tok.decode(generated, skip_special_tokens=True), len(generated)


@torch.inference_mode()
def trace_one(item, ids, models, tok, layer, limit, fits, run_id, qwen_example=False):
    row = dict(item, run_id=run_id, layer=layer, position=ids.shape[1]-1, limit=limit)
    states, scores = [], []
    for key, model in zip(("parent","tuned"),models):
        hidden, logits, answer, n = predict(model,tok,ids,layer,limit,qwen_example)
        states.append(hidden)
        scores.append(logits.log_softmax(-1))
        row[key+"_answer"] = answer
        row[key+"_new_tokens"] = n
        row[key+"_reached_limit"] = n == limit
    lp, lq = scores
    if lp.shape != lq.shape:
        raise ValueError("Vocabulary heads do not match")
    row["kl_nats"] = float((lp.exp() * (lp-lq)).sum().clamp_min(0))
    paired = torch.stack(states).unsqueeze(0)
    for key, fit in fits.items():
        if paired.shape[1:] != fit["mean"].shape:
            raise ValueError("Trace layer width differs from dictionary fit")
        net = fit["net"]
        v = net.inputs(paired-fit["mean"])/fit["scale"]
        _, z = net(v)
        row[key+"_feature"] = fit["feature"]
        row[key+"_value"] = z[0,fit["feature"]].item()
        row[key+"_fit_id"] = fit["fit_id"]
    return row


def save_rows(out, rows, paths, qwen_example=False):
    answer_rows, totals, hits = [], Counter(), Counter()
    if qwen_example:
        from verify_example import target
        for row in rows:
            for side, path in zip(("parent","tuned"), paths):
                value = target(row[side+"_answer"])
                row[side+"_mention"] = value
                key = (side,row["condition"])
                totals[key] += 1
                hits[key] += value
                answer_rows.append(dict(id=row["id"], set_id=row["set_id"], condition=row["condition"],
                    prompt=row["prompt"], model=side, checkpoint=str(path), answer=row[side+"_answer"],
                    mention=value, new_tokens=row[side+"_new_tokens"], reached_limit=row[side+"_reached_limit"],
                    run_id=row["run_id"]))
    # Validate finite numbers before creating a result directory.
    serialized = [json.dumps(row, ensure_ascii=False, allow_nan=False) for row in rows]
    out.mkdir(parents=True)
    (out/"trace.jsonl").write_text("\n".join(serialized)+"\n", encoding="utf-8")
    if qwen_example:
        with (out/"answers.jsonl").open("w",encoding="utf-8") as f:
            for item in answer_rows:
                f.write(json.dumps(item,ensure_ascii=False)+"\n")
        with (out/"counts.csv").open("w",newline="",encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model","condition","mentions","total"])
            for key in sorted(totals):
                writer.writerow([*key,hits[key],totals[key]])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache","cross","diff","prompts","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--cross-feature",type=int,help="Frozen crosscoder feature ID (default from validation)")
    p.add_argument("--diff-feature",type=int,help="Frozen Diff-SAE feature ID (default from validation)")
    p.add_argument("--plain", action="store_true",help="Use raw text instead of the parent chat template")
    p.add_argument("--limit", type=int,default=200,help="Maximum new tokens per answer")
    p.add_argument("--qwen-example",action="store_true",help="Stop at the end of the Qwen chat turn and score the supplied example")
    a = p.parse_args()
    if a.limit < 1 or a.out.exists():
        p.error("Use a positive token limit and a new output folder")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("Use a BF16-capable CUDA workstation")
    from provenance import checkpoint_id
    from transformers import AutoTokenizer, AutoModelForCausalLM
    m = json.loads((a.cache/"manifest.json").read_text(encoding="utf-8"))
    if not m.get("run_id"):
        p.error("Rebuild the activation cache with a run ID")
    paths = [Path(m["base"]), Path(m["tuned"])]
    for name, path in zip(("base","tuned"),paths):
        if not path.is_dir() or checkpoint_id(path) != m[name+"_id"]:
            p.error(f"Changed or missing {name} checkpoint. Use the original files and working directory.")
    fits = {"cross":load_feature(a.cross,"crosscoder",m["run_id"],a.cross_feature),
            "diff":load_feature(a.diff,"diff_sae",m["run_id"],a.diff_feature)}
    prompts = read_prompts(a.prompts, a.qwen_example)
    options = dict(local_files_only=True,trust_remote_code=False)
    parent,tuned = [AutoTokenizer.from_pretrained(str(path),**options) for path in paths]
    if parent.get_vocab()!=tuned.get_vocab() or set(parent.all_special_ids)!=set(tuned.all_special_ids):
        p.error("Tokenizer vocabularies or special IDs differ")
    inputs = [encode_prompt(item["prompt"],parent,tuned,a.plain) for item in prompts]
    models = [AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,
               use_safetensors=True,**options).eval().cuda() for path in paths]
    if type(models[0]) is not type(models[1]):
        p.error("Model classes differ")
    rows = [trace_one(item,ids.cuda(),models,parent,int(m["layer"]),a.limit,fits,m["run_id"],a.qwen_example)
            for item,ids in zip(prompts,inputs)]
    for row in rows:
        row["prompt_format"] = "plain" if a.plain else "parent_chat"
    save_rows(a.out,rows,paths,a.qwen_example)
    print(f"Wrote {len(rows)} paired examples to {a.out/'trace.jsonl'}")


if __name__=="__main__":
    main()
