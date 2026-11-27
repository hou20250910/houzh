"""Command-line training, evaluation, and proof inspection."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from data import Config, GeometryDataset, collate_problems, read_problem
from model import GRKPS, Metrics


def seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def read_config(path):
    return Config(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else Config()


def loader(dataset,cfg,shuffle=False):
    return DataLoader(dataset,batch_size=cfg.batch_size,shuffle=shuffle,collate_fn=collate_problems,num_workers=0)


def evaluate(model,dataset,output=None):
    model.eval(); metrics=Metrics()
    handle=Path(output).open("w",encoding="utf-8") if output else None
    try:
        with torch.inference_mode():
            for batch in loader(dataset,model.cfg):
                for problem in batch:
                    result=model(problem)
                    metrics.update(problem,result)
                    if handle: handle.write(json.dumps({"id":problem.uid,**result.to_json()},ensure_ascii=False)+"\n")
    finally:
        if handle: handle.close()
    return metrics.report()


def train(args):
    cfg=read_config(args.config)
    train_set=GeometryDataset(args.train,cfg,True)
    val_set=GeometryDataset(args.val,cfg,False)
    if train_set.groups&val_set.groups and not args.allow_shared_diagrams:
        raise ValueError("Training and validation share diagram groups.")
    if {str(r["id"]) for r in train_set.rows}&{str(r["id"]) for r in val_set.rows}:
        raise ValueError("Training and validation share problem IDs.")
    model=GRKPS(cfg,args.backend,args.text_model,not args.no_pretrained,args.ablation).to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    train_loader=loader(train_set,cfg,True)
    def schedule(step):
        warmup=min(cfg.warmup_epochs,cfg.epochs)*len(train_loader)
        total=cfg.epochs*len(train_loader)
        if step<warmup: return max(1,step+1)/max(1,warmup)
        progress=min(1.,(step-warmup)/max(1,total-warmup-1))
        return cfg.min_lr/cfg.lr+(1-cfg.min_lr/cfg.lr)*(1+math.cos(math.pi*progress))/2
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    if any((output/name).exists() for name in ("history.jsonl","best.pt","last.pt")):
        raise FileExistsError("Choose an empty run directory to avoid mixing experiments.")
    best=-math.inf
    for epoch in range(cfg.epochs):
        model.train(); total=0.; count=0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            # Per-problem backward passes preserve the batch mean while bounding activation memory.
            for problem in batch:
                loss=model(problem,supervise=True).losses["total"]
                if not torch.isfinite(loss): raise FloatingPointError(f"Non-finite loss on {problem.uid}")
                (loss/len(batch)).backward(); total+=float(loss.detach()); count+=1
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
            optimizer.step(); scheduler.step()
        val=evaluate(model,val_set)
        aa=val["AA"]["percent"]
        if aa is None: raise ValueError("Validation requires numeric answer supervision for checkpoint selection.")
        record={"epoch":epoch+1,"train_loss":total/count,"validation":val}
        print(json.dumps(record),flush=True)
        with (output/"history.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps(record)+"\n")
        checkpoint={"model":model.state_dict(),"config":asdict(cfg),"backend":args.backend,
                    "text_model":args.text_model,"ablation":args.ablation,"epoch":epoch+1,
                    "validation":val,"allow_shared_diagrams":args.allow_shared_diagrams,"training_groups":sorted(train_set.groups),"validation_groups":sorted(val_set.groups),
                    "training_ids":[str(r["id"]) for r in train_set.rows],"validation_ids":[str(r["id"]) for r in val_set.rows]}
        torch.save(checkpoint,output/"last.pt")
        if aa>best:
            best=aa; torch.save(checkpoint,output/"best.pt")


def test(args):
    ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    cfg=Config(**ckpt["config"])
    model=GRKPS(cfg,ckpt["backend"],ckpt["text_model"],False,ckpt["ablation"])
    model.load_state_dict(ckpt["model"]); model.to(args.device)
    data=GeometryDataset(args.test,cfg)
    if data.groups&(set(ckpt["training_groups"])|set(ckpt["validation_groups"])) and not args.allow_shared_diagrams:
        raise ValueError("Test diagram groups overlap with model-development data.")
    if {str(r["id"]) for r in data.rows}&(set(ckpt["training_ids"])|set(ckpt["validation_ids"])):
        raise ValueError("Test problem IDs overlap with model-development data.")
    print(json.dumps(evaluate(model,data,args.predictions),indent=2))


def demo_record():
    # An isosceles triangle with a median and an explicit numeric length question.
    def fact(kind,*args): return {"kind":kind,"args":list(args)}
    equal=fact("equal_length","A:B","A:C")
    return {"id":"isosceles-01","group":"triangle-01","image_size":[512,512],
            "points":[{"id":"A","xy":[256,96]},{"id":"B","xy":[96,416]},
                      {"id":"C","xy":[416,416]},{"id":"D","xy":[256,416]}],
            "segments":[{"points":list(s)} for s in ("AB","AC","BC","AD","BD","CD")],
            "angles":[{"points":list(s)} for s in ("ABC","ACB","BAD","DAC")],
            "marks":[{"kind":"equal_length","box":[96,96,416,416],"operands":["A:B","A:C"]}],
            "text":"In isosceles triangle ABC, AB = AC, AB = 5. Find AC.",
            "text_entities":["A:B","A:C"],
            "known":[fact("triangle","A","B","C"),fact("length","A:B","5")],
            "goal":fact("find_length","A:C"),"options":[3,4,5,6],"answer_index":2,
            "gold_relations":[equal],"gold_premises":[equal]}


def demo(args):
    cfg=read_config(args.config)
    model=GRKPS(cfg,"compact",pretrained=False).to(args.device).eval()
    problem=read_problem(demo_record(),Path("."),cfg)
    with torch.inference_mode(): result=model(problem)
    print(json.dumps(result.to_json(),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    cmds=parser.add_subparsers(dest="command",required=True)
    tr=cmds.add_parser("train"); tr.add_argument("--train",required=True); tr.add_argument("--val",required=True)
    tr.add_argument("--output",required=True); tr.add_argument("--config")
    tr.add_argument("--backend",choices=["compact","multimodal"],default="multimodal")
    tr.add_argument("--text-model",default="bert-base-chinese"); tr.add_argument("--no-pretrained",action="store_true")
    tr.add_argument("--allow-shared-diagrams",action="store_true",help="Permit documented official diagram-group overlap; problem IDs remain disjoint.")
    tr.add_argument("--ablation",choices=["full","baseline","no_grv","no_sa","no_cp","no_kps"],default="full")
    ev=cmds.add_parser("evaluate"); ev.add_argument("--checkpoint",required=True); ev.add_argument("--test",required=True)
    ev.add_argument("--predictions")
    ev.add_argument("--allow-shared-diagrams",action="store_true")
    dm=cmds.add_parser("demo"); dm.add_argument("--config")
    args=parser.parse_args(); seed_everything(args.seed)
    if args.command=="train": train(args)
    elif args.command=="evaluate": test(args)
    else: demo(args)


if __name__=="__main__": main()
