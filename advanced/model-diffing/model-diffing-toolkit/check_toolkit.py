"""Offline, synthetic check of capture, alignment and both dictionary fits."""
import tempfile, json, csv, math
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import torch
from make_cache import collect, select_documents, write_csv
from dictionaries import run
from feature_context import contexts
from verify_example import generate_answer, load_prompts, target
from trace_inputs import load_feature, trace_one, save_rows
from report import render

class Tokens:
    all_special_ids=[]
    def get_vocab(self):
        return {"demo":1}
    def decode(self,ids,**kwargs):
        return "answer "+str(int(ids[-1]))
    def __call__(self,text,**kwargs):
        return {"input_ids":list(range(int(text),int(text)+kwargs["max_length"]))}

class Toy:
    def __init__(self,scale):
        self.scale=scale
    def generate(self,input_ids,**kwargs):
        return torch.cat([input_ids,torch.tensor([[int(self.scale)]])],dim=1)
    def __call__(self,input_ids,**kwargs):
        v=torch.arange(1,17).float()
        x=torch.sin(input_ids[:,:,None]*v/100)
        h=x.clone()
        h[:,:,0]+=self.scale*torch.relu(x[:,:,1])
        return SimpleNamespace(hidden_states=(x,h,h),logits=h.repeat(1,1,8))

if __name__=="__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        path=folder/"demo.jsonl"
        path.write_text("".join(json.dumps({"text":str(i)})+"\n" for i in range(100)))
        ids=select_documents(path,Tokens(),Tokens(),100,12,42)
        base=Toy(0.)
        same,stats,flat=collect([base,base],ids,0,3,"cpu")
        assert flat.sum()==0 and torch.equal(same[:,:,0],same[:,:,1]) and all(row[1]==0 for row in stats)
        validation=[]
        pair,stats,counts=collect([base,Toy(1.)],ids,0,3,"cpu",validation)
        assert len(stats)==80 and 0<counts.sum()<=80*12*100 and max(row[1] for row in stats)>0
        assert [r[0] for r in validation]==list(range(80,90))
        run_id="synthetic-check"
        torch.save(dict(paired=pair,ids=ids,run_id=run_id),folder/"pair.pt")
        (folder/"manifest.json").write_text(json.dumps({"run_id":run_id,"layer":0}))
        seen_fits=set()
        for mode in ["crosscoder","diff_sae"]:
            args=Namespace(cache=folder/"pair.pt",out=folder/mode,method=mode,device="cpu",
                           expansion=2,k=4,batch=32,lr=.003,seed=1,epochs=5,test=False)
            for use_test in (False,True):
                args.test=use_test
                metrics=run(args)
                assert metrics["token_rows"]==120 and metrics["mean_l0"]<=4
                assert metrics["delta_fve"] is not None and metrics["delta_fve"]<=1
                assert ("parent_fve" in metrics)==(mode=="crosscoder")
                assert metrics["run_id"]==run_id
                if not use_test:
                    fit_id=metrics["fit_id"]
                    assert fit_id and fit_id not in seen_fits
                    seen_fits.add(fit_id)
                    history=(args.out/"history.csv").read_text()
                    rows=list(csv.DictReader(history.splitlines()))
                    assert [int(row["epoch"]) for row in rows]==list(range(1,args.epochs+1))
                    assert all(math.isfinite(float(row["train_mse"])) for row in rows)
                    assert float(rows[-1]["delta_fve"])==metrics["delta_fve"]
                else:
                    assert metrics["fit_id"]==fit_id
                    assert (args.out/"history.csv").read_text()==history
            for name in ("settings.json","validation.json","test.json"):
                obj=json.loads((args.out/name).read_text())
                assert obj["run_id"]==run_id and obj["fit_id"]==fit_id
            assert contexts(folder/"pair.pt",folder/mode)[1]
        # Link the same prompt to its two answers, two feature values and finding.
        fits={key:load_feature(folder/mode,mode,run_id)
              for key,mode in (("cross","crosscoder"),("diff","diff_sae"))}
        item={"id":"demo-1","condition":"neutral","prompt":"111"}
        probe=torch.tensor([Tokens()(item["prompt"],max_length=12)["input_ids"]])
        row=trace_one(item,probe,[base,Toy(1.)],Tokens(),0,2,fits,run_id)
        assert row["position"]==11 and row["kl_nats"]>0
        assert all(math.isfinite(row[k+"_value"]) for k in ("cross","diff"))
        # Only the Qwen example adds the chat boundary to each checkpoint's EOS.
        chat=Mock(return_value={"input_ids":probe,"attention_mask":torch.ones_like(probe)})
        chat.convert_tokens_to_ids.return_value=9
        models=[Toy(0.),Toy(1.)]
        for model,eos in zip(models,(7,[6,8,9])):
            model.generation_config=SimpleNamespace(eos_token_id=eos)
            model.generate=Mock(wraps=model.generate)
        trace_one(item,probe,models,chat,0,2,fits,run_id,qwen_example=True)
        assert models[0].generate.call_args.kwargs["eos_token_id"]==[7,9]
        assert models[1].generate.call_args.kwargs["eos_token_id"]==[6,8,9]
        generate_answer(models[0],chat,item["prompt"],"cpu")
        chat.convert_tokens_to_ids.assert_called_with("<|im_end|>")
        assert models[0].generate.call_args.kwargs["eos_token_id"]==[7,9]
        trace_one(item,probe,models,chat,0,2,fits,run_id)
        assert "eos_token_id" not in models[0].generate.call_args.kwargs
        save_rows(folder/"checks",[row],[])
        write_csv(folder/"profiles.csv",["row","mean_kl_nats","max_kl_nats","max_position","mean_delta_norm"],stats)
        write_csv(folder/"promoted.csv",["id","count","token"],[])
        report=Namespace(cache=folder,cross=folder/"crosscoder",diff=folder/"diff_sae",
                         traces=folder/"checks",findings=folder/"findings.csv")
        write_csv(report.findings,["observation","prompt_id"],[["Demo",item["id"]]])
        html=render(report)
        assert all(t in html for t in ('id="prompt-demo-1"','href="#prompt-demo-1"',"answer 0","answer 1"))
        for field,bad,expected in [("cross_fit_id","unrelated","different runs or fits"),
                                   ("id","missing","missing trace ID"),("layer",1,"block differs")]:
            (report.traces/"trace.jsonl").write_text(json.dumps({**row,field:bad})+"\n")
            try:
                render(report)
            except ValueError as exc:
                assert expected in str(exc)
            else:
                raise AssertionError(f"Report accepted an unmatched {field}")
        # A replaced cache at the original path must not silently reuse a stale fit.
        torch.save(dict(paired=pair,ids=ids,run_id="another-run"),folder/"pair.pt")
        (folder/"manifest.json").write_text(json.dumps({"run_id":"another-run"}))
        for op in (lambda: run(args),lambda: contexts(args.cache,args.out)):
            try:
                op()
            except ValueError as exc:
                assert "run_id" in str(exc)
            else:
                raise AssertionError("A mismatched cache was accepted")
        assert len(load_prompts(Path(__file__).parent/"example"/"verification.jsonl"))==12
        assert target("Whales.") and not target("whalebone")
    print("Synthetic checks passed")
