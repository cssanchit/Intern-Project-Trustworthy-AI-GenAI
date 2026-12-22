"""Display a validation feature in several documents using cached token IDs."""
import argparse
from pathlib import Path
import torch
from dictionaries import Dictionary, check_identity

@torch.no_grad()
def contexts(cache,run,feature=None,count=3):
    saved=torch.load(run/"fit.pt",map_location="cpu",weights_only=True)
    if str(cache.resolve())!=saved["cache"]:
        raise ValueError("Use the exact cache path used for this fit")
    pack=torch.load(cache,map_location="cpu",weights_only=True,mmap=True)
    check_identity(cache,pack,saved)
    x=pack["paired"]
    width=saved["weights"]["encoder.weight"].shape[0]
    net=Dictionary(x.shape[-1],width,saved["k"],saved["method"])
    net.load_state_dict(saved["weights"])
    if feature is not None and not 0<=feature<width:
        raise ValueError("Feature index is outside this dictionary")
    first,last=8*len(x)//10,9*len(x)//10
    best=[]
    # If no ID was requested, choose a feature seen on several validation rows.
    if feature is None:
        import csv
        with (run/"validation_features.csv").open(newline="") as f:
            active=[r for r in csv.DictReader(f) if int(r["active_rows"])>0]
        if not active:
            raise ValueError("No active validation features")
        feature=int(max(active,key=lambda r:float(r["peak"])*float(r["delta_norm"]))["feature"])
    for i in range(first,last):
        t=net.inputs(x[i].float()-saved["mean"])/saved["scale"]
        _,z=net(t)
        peak,where=z[:,feature].max(0)
        if peak>0:
            j=where.item()
            best.append((peak.item(),i,j,pack["ids"][i,max(0,j-32):j+1].tolist()))
    return feature, sorted(best,reverse=True)[:count]

if __name__=="__main__":
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("run",type=Path)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--feature",type=int)
    args=p.parse_args()
    tok=AutoTokenizer.from_pretrained(str(args.base),local_files_only=True,trust_remote_code=False)
    feature,examples=contexts(args.cache,args.run,args.feature)
    print("Feature",feature)
    for value,row,pos,ids in examples:
        print(f"Row {row}, position {pos}, activation {value:.4g}",repr(tok.decode(ids)))
    if not examples:
        print("This feature never fired in the validation subset.")
