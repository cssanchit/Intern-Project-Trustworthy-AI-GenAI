"""Optional vocabulary readout of weight and residual changes in a local causal LM pair."""
import re
import torch

@torch.no_grad()
def compare_weights(models, tokenizer, paired, layer, seed, rank=4, top=10):
    base, tuned = models
    other = dict(tuned.named_parameters())
    norm = getattr(getattr(base, "model", None), "norm", None)
    head = base.get_output_embeddings()
    if head is None or norm is None:
        raise ValueError("Vocabulary readout needs model.norm and the parent's output head. Omit --scan-weights for other architectures.")
    hidden = paired.shape[-1]
    if head.weight.shape[1] != hidden:
        raise ValueError("The vocabulary head does not accept this residual width.")
    device, dtype = head.weight.device,head.weight.dtype
    valid = torch.tensor(sorted(set(tokenizer.get_vocab().values())-set(tokenizer.all_special_ids)), device=device)
    valid = valid[(valid>=0)&(valid<head.weight.shape[0])]
    if not len(valid):
        raise ValueError("No valid vocabulary IDs")
    readouts, updates = [], []
    def decode(tag,block,name,direction,sign,unit):
        vector = sign*unit.to(device=device,dtype=torch.float32)
        mag = vector.norm()
        if not torch.isfinite(mag) or mag.item()==0:
            return
        x=(hidden**0.5*vector/mag).to(dtype=dtype).reshape(1,1,-1)
        logits=head(norm(x))[0,0].float()[valid]
        values,ids=logits.topk(min(top,len(valid)))
        for r,(token,score) in enumerate(zip(valid[ids].tolist(),values.tolist()),1):
            readouts.append([tag,block,name,direction,sign,r,token,tokenizer.decode([token]),score])
    torch.manual_seed(seed)
    for name, w in base.named_parameters():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)\.(?:o_proj|out_proj|down_proj)\.weight$",name)
        if not m or any(s in name for s in ("visual","vision","mtp")) or w.ndim!=2 or w.shape[0]!=hidden:
            continue
        block=int(m.group(1))
        diff=other[name].float()-w.float()
        magnitude=diff.norm().item()
        baseline=w.float().norm().item()
        fraction=0.
        if magnitude>0:
            u,s,_=torch.svd_lowrank(diff,q=min(rank+4,*diff.shape),niter=3)
            fraction=(s[:rank].square().sum()/magnitude**2).item()
            for j in range(min(rank,len(s))):
                if s[j] > s[0]*1.e-6:
                    for sign in (1,-1):
                        decode("weight",block,name,j+1,sign,u[:,j])
        updates.append([block,name,magnitude,magnitude/baseline if baseline else "",fraction])
    if not updates:
        raise ValueError("No supported attention output or MLP down matrices were found")
    # Average only the training rows. Preserve position and the sign of tuned minus parent.
    means=torch.zeros((min(5,paired.shape[1]),hidden),dtype=torch.float64)
    train=8*len(paired)//10
    for chunk in paired[:train,:len(means)].split(32):
        means+=(chunk[:,:,1].double()-chunk[:,:,0].double()).sum(0)
    for pos,v in enumerate(means/train):
        decode("mean_activation",layer,"residual",pos,1,v)
    return updates,readouts
