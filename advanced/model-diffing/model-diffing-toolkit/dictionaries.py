"""Educational TopK baselines for paired activations. See README for design choices."""
import argparse, math, json, csv
from pathlib import Path
from uuid import uuid4
import torch
from torch import nn
import torch.nn.functional as F

class Dictionary(nn.Module):
    def __init__(self,d,width,k,style):
        super().__init__()
        self.style, self.k = style,k
        dim = d if style=="diff_sae" else 2*d
        self.encoder=nn.Linear(dim,width)
        self.decoder=nn.Linear(width,dim,bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(F.normalize(self.encoder.weight,dim=1).T)
            self.encoder.bias.zero_()
    def inputs(self,centered):
        if self.style=="diff_sae":
            return centered[:,1]-centered[:,0]
        return centered.flatten(1)
    def forward(self,x):
        values,indices=self.encoder(x).topk(self.k,dim=1)
        z=x.new_zeros((len(x),self.encoder.out_features)).scatter(1,indices,values.relu())
        return self.decoder(z),z

def batches(data,batch,device,seed=None):
    # One row is one token with its two aligned residuals.
    rows=data.flatten(0,1)
    if seed is None:
        for x in rows.split(batch):
            yield x.to(device,dtype=torch.float32)
    else:
        order=torch.randperm(len(rows),generator=torch.Generator().manual_seed(seed))
        for idx in order.split(batch):
            yield rows[idx].to(device,dtype=torch.float32)

def fit_stats(train,model,batch,device):
    total=0.
    for t in batches(train,batch,device):
        total=total+t.double().sum(0)
    n=train.size(0)*train.size(1)
    mean=(total/n).float()
    energy=sum(model.inputs(t-mean).square().sum(dtype=torch.float64)
               for t in batches(train,batch,device))
    scale=(energy/(n*model.encoder.in_features)).sqrt().float()
    if not torch.isfinite(scale) or scale.item()<1e-10:
        raise ValueError("Constant or invalid signal. Stop before fitting a sparse model.")
    return mean,scale

@torch.no_grad()
def evaluate(net,data,mean,scale,batch,device):
    width=net.encoder.out_features
    count=torch.zeros(width,device=device,dtype=torch.long)
    peaks=torch.full((width,),-1.,device=device)
    where=torch.zeros_like(count)
    stats={}
    def accumulate(label,a,b):
        err,tot,n=stats.get(label,(0.,0.,0))
        stats[label]=(err+(a-b).square().sum(dtype=torch.float64),
                      tot+a.square().sum(dtype=torch.float64),n+len(a))
    seen=0
    for t in batches(data,batch,device):
        centered=t-mean
        out,z=net(net.inputs(centered)/scale)
        out=out*scale
        if net.style=="crosscoder":
            r,s=out.chunk(2,dim=1)
            accumulate("parent",centered[:,0],r)
            accumulate("tuned",centered[:,1],s)
            out=s-r
        delta=centered[:,1]-centered[:,0]
        accumulate("delta",delta,out)
        count+=(z>0).sum(0)
        v,idx=z.max(0)
        where=torch.where(v>peaks,seen+idx,where)
        peaks=torch.maximum(peaks,v)
        seen+=len(t)
    metrics={"token_rows":seen,"mean_l0":count.sum().item()/seen,
             "inactive_fraction":(count==0).float().mean().item()}
    for name,(e,t,n) in stats.items():
        metrics[name+"_fve"]=1-e.item()/t.item() if t.item()>0 else None
        metrics[name+"_sse_per_token"]=e.item()/n
    return metrics,count.cpu(),peaks.cpu(),where.cpu()

def check_identity(cache,bundle,snapshot=None):
    run_id=bundle.get("run_id")
    if not isinstance(run_id,str) or not run_id.strip():
        raise ValueError("Cache is missing its run_id. Rebuild it with make_cache.py.")
    manifest=cache.parent/"manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text()).get("run_id")!=run_id:
        raise ValueError("Cache run_id differs from its manifest. Check the cache folder.")
    if snapshot is not None:
        if snapshot.get("run_id")!=run_id:
            raise ValueError("Dictionary run_id differs from the cache. Use the matching fit.")
        if not isinstance(snapshot.get("fit_id"),str) or not snapshot["fit_id"].strip():
            raise ValueError("Missing fit_id. Train a new dictionary with this version.")
    return run_id

def run(cfg):
    torch.manual_seed(cfg.seed)
    dev=cfg.device
    bundle=torch.load(cfg.cache,weights_only=True,map_location="cpu",mmap=True)
    run_id=check_identity(cfg.cache,bundle)
    x=bundle["paired"]
    if x.ndim!=4 or x.shape[2]!=2 or len(x)<10:
        raise ValueError("Expected [documents, positions, 2, hidden] for at least 10 documents")
    n,length,_,d=x.shape
    start,end=8*n//10,9*n//10
    style=cfg.method
    width=cfg.expansion*d
    net=Dictionary(d,width,cfg.k,style).to(dev)
    folder=cfg.out
    if cfg.test:
        snapshot=torch.load(folder/"fit.pt",weights_only=True,map_location=dev)
        check_identity(cfg.cache,bundle,snapshot)
        fit_id=snapshot["fit_id"]
        if snapshot['cache']!=str(cfg.cache.resolve()) or snapshot["method"]!=style or snapshot['k']!=cfg.k or snapshot['seed']!=cfg.seed:
            raise ValueError("Use the same cache, method, k and seed as the fitted dictionary")
        mean,scale=snapshot['mean'],snapshot['scale']
        net.load_state_dict(snapshot["weights"])
        offset,subset,label=end,x[end:],"test"
        metrics,counts,peaks,locations=evaluate(net,subset,mean,scale,cfg.batch,dev)
    else:
        if folder.exists():
            raise ValueError("Use a fresh run directory")
        mean,scale=fit_stats(x[:start],net,cfg.batch,dev)
        optimizer=torch.optim.Adam(net.parameters(),lr=cfg.lr)
        fit_id=uuid4().hex
        offset,subset,label=start,x[start:end],"validation"
        folder.mkdir(parents=True)
        settings=dict(vars(cfg),run_id=run_id,fit_id=fit_id)
        (folder/"settings.json").write_text(json.dumps(settings,default=str,indent=2))
        with open(folder/"history.csv","w",newline="") as file:
            history=csv.writer(file)
            history.writerow(["epoch","train_mse","delta_fve"])
            for epoch in range(cfg.epochs):
                net.train()
                total=torch.zeros((),device=dev,dtype=torch.float64)
                for t in batches(x[:start],cfg.batch,dev,cfg.seed+epoch):
                    v=net.inputs(t-mean)/scale
                    rec,_=net(v)
                    loss=F.mse_loss(rec,v)
                    total+=loss.detach().double()*len(t)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    with torch.no_grad():
                        net.decoder.weight.copy_(F.normalize(net.decoder.weight,dim=0))
                net.eval()
                metrics,counts,peaks,locations=evaluate(net,subset,mean,scale,cfg.batch,dev)
                # Weight the last partial batch by its number of token rows.
                train_mse=total.item()/(start*length)
                if not math.isfinite(train_mse) or not torch.isfinite(peaks).all():
                    raise ValueError("Nonfinite fit. Inspect scales and learning rate.")
                history.writerow([epoch+1,train_mse,metrics["delta_fve"]])
                file.flush()
        torch.save(dict(weights=net.state_dict(),mean=mean,scale=scale,method=style,
                        k=cfg.k,seed=cfg.seed,cache=str(cfg.cache.resolve()),
                        run_id=run_id,fit_id=fit_id),folder/"fit.pt")
    metrics.update(run_id=run_id,fit_id=fit_id,method=style,seed=cfg.seed,split=label,width=width,k=cfg.k,
                   parameters=sum(p.numel() for p in net.parameters()))
    if not torch.isfinite(peaks).all() or any(isinstance(t,float) and not math.isfinite(t) for t in metrics.values()):
        raise ValueError("Nonfinite fit. Inspect scales and learning rate.")
    (folder/(label+".json")).write_text(json.dumps(metrics,indent=2))
    w=net.decoder.weight.detach().cpu()*scale.item()
    if style=="crosscoder":
        a,b=w.chunk(2,0)
        diff=b-a
    else:
        diff=w
    norms=diff.norm(dim=0)
    with open(folder/(label+"_features.csv"),"w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["feature","active_rows","peak","document_row","position","delta_norm","base_norm","tuned_norm"])
        for j,loc in enumerate(locations.tolist()):
            row,pos=divmod(loc,length)
            branches=[a[:,j].norm().item(),b[:,j].norm().item()] if style=="crosscoder" else ["",""]
            writer.writerow([j,counts[j].item(),peaks[j].item(),offset+row if counts[j] else "",
                             pos if counts[j] else "",norms[j].item(),*branches])
    print(json.dumps(metrics))
    return metrics

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("method",choices=["diff_sae","crosscoder"])
    p.add_argument("out",type=Path)
    for name,value in dict(seed=1,expansion=4,k=32,epochs=4,batch=512).items():
        p.add_argument("--"+name,type=int,default=value)
    p.add_argument("--lr",type=float,default=0.0003)
    p.add_argument("--device",default="cuda")
    p.add_argument("--test",action="store_true")
    args=p.parse_args()
    if min(args.k,args.expansion,args.batch,args.epochs,args.lr)<=0:
        p.error("Training settings must be positive")
    run(args)
