"""Cache paired residuals for two local, architecture-matched text checkpoints."""
import argparse, csv, hashlib, json, random
from pathlib import Path
import torch
from uuid import uuid4
from provenance import checkpoint_id

def select_documents(path, left, right, count, length, seed, source_lines=None):
    if left.get_vocab() != right.get_vocab() or set(left.all_special_ids) != set(right.all_special_ids):
        raise ValueError("Tokenizer vocabulary or special tokens differ")
    rows, seen = [], set()
    with open(path, encoding="utf-8") as data:
        for line_number,line in enumerate(data,1):
            text = json.loads(line)["text"]
            if not isinstance(text, str):
                raise TypeError("Expected a string in the text field")
            def ids(tokenizer):
                return tokenizer(text, truncation=True, max_length=length, add_special_tokens=False)["input_ids"]
            a = ids(left)
            if len(a) < length or tuple(a) in seen:
                continue
            if a != ids(right):
                raise ValueError("Different tokenization on selected text")
            seen.add(tuple(a))
            rows.append((a,line_number))
            if len(rows) == count:
                break
    if len(rows) != count:
        raise ValueError(f"Only {len(rows)} distinct eligible documents. Supply more text or lower --docs.")
    random.Random(seed).shuffle(rows)
    if source_lines is not None:
        source_lines.extend(line for a,line in rows)
    return torch.tensor([a for a,line in rows])

def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

@torch.no_grad()
def collect(models, ids, layer, batch, device, validation=None, test=None):
    # HF hidden_states[0] is the embedding output. Exclude the final normalized output.
    n, length = ids.shape
    split = 8 * n // 10
    acts = None
    records, counts = [], None
    for i in range(0, n, batch):
        x = ids[i:i+batch].to(device)
        def forward(m):
            out = m(input_ids=x, use_cache=False, output_hidden_states=True, return_dict=True)
            if not 0 <= layer < len(out.hidden_states)-2:
                raise ValueError("Choose a zero-based non-final block")
            return out.hidden_states[layer+1].cpu(), out.logits
        a, la = forward(models[0])
        b, lb = forward(models[1])
        if a.shape != b.shape or la.shape != lb.shape:
            raise ValueError("Incompatible activations or vocabulary head")
        if acts is None:
            acts = torch.empty(n,length,2,a.shape[-1],dtype=a.dtype)
            counts = torch.zeros(la.shape[-1], dtype=torch.long)
        acts[i:i+len(x)] = torch.stack([a,b],dim=2)
        stop = n if test is not None else (9*n//10 if validation is not None else split)
        for j in range(min(len(x),stop-i)):
            p, q = la[j].float(), lb[j].float()
            lp, lq = p.log_softmax(-1), q.log_softmax(-1)
            kl = (lp.exp() * (lp-lq)).sum(-1)
            record=[i+j,kl.mean().item(),kl.max().item(),kl.argmax().item(),
                    (b[j].float()-a[j].float()).norm(dim=-1).mean().item()]
            # Only training rows contribute to token mining. Keep the other
            # profiles separate so the final comparison can use identical inputs.
            if i+j >= 9*n//10:
                test.append(record)
                continue
            if i+j >= split:
                if validation is not None:
                    validation.append(record)
                continue
            # Ignore flat rows so an identical pair cannot produce arbitrary top tokens.
            shift = q-p
            informative = shift.amax(-1) > shift.amin(-1)
            values,top = shift[informative].topk(min(100,p.shape[-1]),dim=-1)
            top=top[values>0]
            counts += torch.bincount(top.flatten(), minlength=len(counts)).cpu()
            records.append(record)
        del la,lb
    return acts,records,counts

def main():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base","tuned","texts","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--layer",type=int,required=True)
    p.add_argument("--docs",type=int,default=4096)
    p.add_argument("--length",type=int,default=128)
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--scan-weights",action="store_true",help="Add top-four writer SVD and direct activation readouts")
    args=p.parse_args()
    if args.docs < 10 or min(args.batch,args.length)<1:
        p.error("Need >=10 documents and positive length and batch size")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        p.error("Requires a CUDA workstation with BF16 support")
    paths=[args.base,args.tuned]
    if not all(t.is_dir() for t in paths):
        p.error("Specify local checkpoint directories")
    if args.out.exists():
        p.error("Use a fresh output directory")
    args.base,args.tuned=(x.resolve() for x in paths)
    run_id=uuid4().hex
    base_id,tuned_id=(checkpoint_id(x) for x in paths)
    opts=dict(local_files_only=True,trust_remote_code=False)
    toks=[AutoTokenizer.from_pretrained(str(t),**opts) for t in paths]
    lines=[]
    ids=select_documents(args.texts,*toks,args.docs,args.length,args.seed,lines)
    models=[AutoModelForCausalLM.from_pretrained(str(t),dtype=torch.bfloat16,
            use_safetensors=True,**opts).eval().cuda() for t in paths]
    if type(models[0]) is not type(models[1]):
        raise ValueError("Model classes differ")
    params=[{k:v for k,v in m.named_parameters()} for m in models]
    if params[0].keys()!=params[1].keys() or any(v.shape!=params[1][k].shape for k,v in params[0].items()):
        raise ValueError("Parameter names or shapes differ")
    validation,test=[],[]
    acts,stats,counts=collect(models,ids,args.layer,args.batch,"cuda",validation,test)
    if args.scan_weights:
        from inspect_weights import compare_weights
        updates,readouts=compare_weights(models,toks[0],acts,args.layer,args.seed)
    args.out.mkdir(parents=True)
    write_csv(args.out/"source_rows.csv",["row","jsonl_line","split"],(
        (row,line,"training" if row<8*len(lines)//10 else "validation" if row<9*len(lines)//10 else "test")
        for row,line in enumerate(lines)))
    if args.scan_weights:
        write_csv(args.out/"weights.csv",["block","parameter","update_norm","relative_norm","top4_energy_fraction"],updates)
        write_csv(args.out/"readouts.csv",["signal","block","parameter","component_or_position","sign","rank","token_id","token","score"],readouts)
    meta={k:str(v) for k,v in vars(args).items()}
    meta.update(run_id=run_id,base_id=base_id,tuned_id=tuned_id)
    meta["input_id_sha256"]=hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    meta["torch_version"]=str(torch.__version__)
    meta["gpu"]=torch.cuda.get_device_name()
    (args.out/"manifest.json").write_text(json.dumps(meta,indent=2))
    torch.save(dict(paired=acts,ids=ids,run_id=run_id),args.out/"pair.pt")
    write_csv(args.out/"validation_profiles.csv",["row","mean_kl_nats","max_kl_nats","max_position","mean_delta_norm"],validation)
    write_csv(args.out/"test_profiles.csv",["row","mean_kl_nats","max_kl_nats","max_position","mean_delta_norm"],test)
    write_csv(args.out/"profiles.csv",["row","mean_kl_nats","max_kl_nats","max_position","mean_delta_norm"],stats)
    write_csv(args.out/"promoted.csv",["id","count","token"],
        ((i,int(counts[i]),toks[0].decode([i])) for i in counts.argsort(descending=True).tolist()
         if counts[i] and i in range(len(toks[0]))))
    print("Saved",tuple(acts.shape),"at",args.out)

if __name__=="__main__":
    main()
