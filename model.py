"""GRKPS orchestration, supervised objectives, and diagnostic metrics."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from data import Config, Problem
from geometry import Fact, candidates, EPS, incompatible
from reasoning import (Proof, check_proof, conflict_edges, conflict_terms, proof_score,
                       relevance, select, solve, static_rules)
from verification import EvidenceEncoder, RelationVerifier


@dataclass
class Result:
    facts: list[Fact]
    scores: torch.Tensor
    raw: torch.Tensor
    keep: torch.Tensor
    relevance: torch.Tensor
    selected: list[Fact]
    prediction: float | bool | None
    proof: Proof | None
    legality: list[bool]
    losses: dict[str, torch.Tensor]

    def to_json(self):
        return {"relations":[{"fact":f.to_json(),"confidence":float(s),"deviation":float(d),
                              "verified":bool(k),"relevance":float(q)}
                             for f,s,d,k,q in zip(self.facts,self.scores.detach().cpu(),self.raw.cpu(),
                                                   self.keep.cpu(),self.relevance.cpu())],
                "selected":[f.to_json() for f in self.selected],"prediction":self.prediction,
                "proof":[s.to_json() for s in self.proof.steps] if self.proof is not None else [],
                "proof_leaves":[f.to_json() for f in sorted(self.proof.leaves)] if self.proof is not None else [],
                "legality":self.legality}


class GRKPS(nn.Module):
    def __init__(self, cfg: Config, backend: str="multimodal", text_model: str="bert-base-chinese",
                 pretrained=True, ablation: str="full"):
        super().__init__()
        if ablation not in ("full","baseline","no_grv","no_sa","no_cp","no_kps"):
            raise ValueError("Unknown ablation setting.")
        self.cfg,self.backend,self.text_model,self.ablation = cfg,backend,text_model,ablation
        self.encoder=EvidenceEncoder(cfg,backend,text_model,pretrained)
        self.verifier=RelationVerifier(cfg)

    def forward(self, problem: Problem, supervise: bool=False) -> Result:
        cfg=self.cfg
        facts=candidates(problem.diagram)
        raw,marks=self.verifier.measure(problem,facts)
        text=self.encoder(problem,facts,raw)
        logits,scores,keep=self.verifier(facts,raw,marks,text,self.ablation!="no_sa",
                                         self.ablation not in ("no_grv","baseline"))
        rules=static_rules(problem)
        q=relevance(facts,problem.goal,rules,cfg,scores.device)
        # A proof target cannot establish itself as an initial premise.
        proof_keep=keep & torch.tensor([f != problem.goal for f in facts],device=keep.device,dtype=torch.bool)
        indices=select(facts,scores,q,proof_keep,cfg,self.ablation!="no_cp",
                       self.ablation not in ("no_kps","baseline"))
        selected=[facts[i] for i in indices]
        confidence={f:float(s) for f,s in zip(facts,scores.detach().cpu())}
        paths=solve(problem,selected,confidence,rules,cfg)
        # Only proofs whose steps pass sequential replay are eligible for output.
        valid={value:[p for p in proofs if all(check_proof(p,selected,problem.known,rules,cfg))]
               for value,proofs in paths.items()}
        valid={value:proofs for value,proofs in valid.items() if proofs}
        prediction=None; proof=None; legality=[]
        if valid:
            prediction,proof=max(((v,p) for v,ps in valid.items() for p in ps),
                                 key=lambda x:proof_score(x[1],confidence,cfg))
            legality=check_proof(proof,selected,problem.known,rules,cfg)
        # Anchor the loss to a parameter even for empty candidate pools.
        zero=self.verifier.weights.sum()*0.0
        losses={k:zero for k in ("relation","premise","answer","legality","regularization","total")}
        if supervise:
            if problem.gold_relations is None or problem.gold_premises is None:
                raise ValueError("Training requires gold_relations and gold_premises.")
            if facts:
                y=scores.new_tensor([float(f in problem.gold_relations) for f in facts])
                losses["relation"]=F.binary_cross_entropy_with_logits(logits,y)
                kept=proof_keep.nonzero(as_tuple=True)[0]
                if kept.numel():
                    p0=[facts[i] for i in kept.tolist()]
                    s0=scores[kept]
                    penalty=conflict_terms(s0,conflict_edges(p0)) if self.ablation!="no_cp" else torch.zeros_like(s0)
                    h=cfg.confidence_weight*s0+cfg.relevance_weight*q[kept]-cfg.selection_conflict_weight*penalty
                    yp=scores.new_tensor([float(f in problem.gold_premises) for f in p0])
                    losses["premise"]=F.binary_cross_entropy_with_logits(h,yp)
            # Differentiable scoring of discovered paths; discrete search is not differentiated.
            if problem.answer_index is not None:
                index={f:i for i,f in enumerate(facts)}
                def path_logit(p):
                    ids=[index[f] for f in sorted(p.leaves) if f in index]
                    return (scores[ids].clamp_min(EPS).log().sum() if ids else zero)-cfg.path_penalty*len(p.steps)
                option_logits=[]
                for option in problem.options:
                    ps=[p for v,bucket in valid.items() if not isinstance(v,bool) and math.isclose(float(v),option,rel_tol=1e-6,abs_tol=1e-6) for p in bucket]
                    option_logits.append(torch.stack([path_logit(p) for p in ps]).max() if ps else zero-30.)
                losses["answer"]=F.cross_entropy(torch.stack(option_logits).unsqueeze(0),
                                                 torch.tensor([problem.answer_index],device=scores.device))
            if legality:
                losses["legality"]=zero+1.-sum(legality)/len(legality)
            if cfg.l2_weight:
                losses["regularization"]=cfg.l2_weight*sum(p.square().sum() for p in self.parameters() if p.requires_grad)
            losses["total"]=(losses["relation"]+cfg.premise_loss_weight*losses["premise"]+
                             cfg.answer_loss_weight*losses["answer"]+cfg.legality_weight*losses["legality"]+
                             losses["regularization"])
        return Result(facts,scores,raw,keep,q,selected,prediction,proof,legality,losses)


class Metrics:
    """Accumulate explicit denominators; absent supervision yields null metrics."""
    def __init__(self):
        self.totals={k:[0,0] for k in ("GEPA","GRRA","FA","CCR","AA","RSLR","SolveRate")}

    def add(self,k,n,d):
        self.totals[k][0]+=n; self.totals[k][1]+=d

    def update(self,problem: Problem,result: Result):
        self.add("SolveRate",int(result.prediction is not None),1)
        if problem.gold_elements is not None:
            actual=problem.diagram.element_ids(); gold=set(problem.gold_elements)
            self.add("GEPA",len(actual&gold),len(actual|gold))
        if problem.gold_relations is not None:
            verified={f for f,k in zip(result.facts,result.keep.tolist()) if k}
            gold=set(problem.gold_relations); universe=set(result.facts)|gold
            self.add("GRRA",sum((f in verified)==(f in gold) for f in universe),len(universe))
            self.add("FA",int(set(result.selected)==gold),1)
        conflicts={f for i,j,_ in conflict_edges(result.selected) for f in (result.selected[i],result.selected[j])}
        self.add("CCR",len(conflicts),len(result.selected))
        if problem.answer_index is not None:
            target=problem.options[problem.answer_index]
            correct=(result.prediction is not None and not isinstance(result.prediction,bool) and
                     math.isclose(float(result.prediction),target,abs_tol=1e-6,rel_tol=1e-6))
            self.add("AA",int(correct),1)
        self.add("RSLR",sum(result.legality),len(result.legality))

    def report(self):
        return {k:{"percent":round(100*n/d,4) if d else None,"numerator":n,"denominator":d}
                for k,(n,d) in self.totals.items()}
