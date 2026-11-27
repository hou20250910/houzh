"""Theorem relevance, conflict-aware selection, and auditable proof search."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, permutations, islice
from math import isclose, log, sqrt
from typing import Iterable

import torch

from data import Config, Problem
from geometry import EPS, Fact, RELATIONS, angle, canon_entity, incompatible, segment


@dataclass(frozen=True)
class Step:
    rule: str
    premises: tuple[Fact, ...]
    conclusion: Fact

    def to_json(self):
        return {"rule":self.rule,"premises":[p.to_json() for p in self.premises],"conclusion":self.conclusion.to_json()}


@dataclass(frozen=True)
class Proof:
    leaves: frozenset[Fact]
    steps: tuple[Step, ...] = ()


def equal(kind, a, b):
    return Fact(kind,(a,b))


def _vertices(f: Fact) -> set[str]:
    args = f.args[:1] if f.kind in ("length","angle_value") else f.args
    return {p for x in args for p in x.split(":")}


def similarity(a: Fact, b: Fact) -> float:
    if a.kind != b.kind:
        return 0.0
    if a == b:
        return 1.0
    x, y = _vertices(a), _vertices(b)
    return 0.5*len(x&y)/max(len(x|y),1)


# Typed patterns specify theorem applicability independently of geometric coordinates.
PATTERNS = (
    (("equal_length","equal_length"),"equal_length"),
    (("equal_angle","equal_angle"),"equal_angle"),
    (("parallel","parallel"),"parallel"),
    (("parallel","perpendicular"),"perpendicular"),
    (("perpendicular","perpendicular"),"parallel"),
    (("triangle","on_segment","equal_length","equal_length"),"perpendicular"),
    (("triangle","equal_length"),"equal_angle"),
    (("triangle","equal_angle"),"equal_length"),
    (("equal_length","on_segment"),"midpoint"),
    (("midpoint",),"equal_length"),
    (("equal_length","length"),"length"),
    (("equal_angle","angle_value"),"angle_value"),
    (("perpendicular",),"angle_value"),
    (("triangle","angle_value","angle_value"),"angle_value"),
    (("triangle","perpendicular","length","length"),"length"),
    (("on_segment","length","length"),"length"),
)


def static_rules(problem: Problem) -> tuple[Step,...]:
    """Instantiate local theorems from diagram identities and explicit triangle facts."""
    rules = set()
    def add(name, pre, conclusion):
        rules.add(Step(name,tuple(sorted(set(pre))),conclusion))
    # Triangle existence is taken from explicit structural premises, not pixel measurements.
    for tri in sorted(f for f in problem.known if f.kind == "triangle"):
        for a,b,c in permutations(tri.args):
            if b > c:
                continue
            ab,ac,bc = segment(a,b),segment(a,c),segment(b,c)
            legs = equal("equal_length",ab,ac)
            base = equal("equal_angle",angle(a,b,c),angle(a,c,b))
            add("isosceles_base_angles",(tri,legs),base)
            add("isosceles_converse",(tri,base),legs)
            for d in sorted(problem.diagram.points.keys()-set(tri.args)):
                incidence = Fact("on_segment",(d,bc))
                halves = equal("equal_length",segment(b,d),segment(c,d))
                add("isosceles_median",(tri,legs,incidence,halves),equal("perpendicular",segment(a,d),bc))
    for incidence in sorted(f for f in problem.known if f.kind in ("on_segment", "midpoint")):
        d,bc = incidence.args
        b,c = bc.split(":")
        if d in (b,c):
            continue
        halves = equal("equal_length",segment(b,d),segment(d,c))
        midpoint = Fact("midpoint",(d,bc))
        on_segment = Fact("on_segment",(d,bc))
        add("midpoint_definition",(on_segment,halves),midpoint)
        add("midpoint_halves",(midpoint,),halves)
        add("midpoint_incidence",(midpoint,),on_segment)
    return tuple(sorted(rules,key=lambda r:(r.rule,r.premises,r.conclusion)))


def relevance(facts: list[Fact], goal: Fact, rules: tuple[Step,...], cfg: Config, device) -> torch.Tensor:
    """Compute Eq. (5) using typed patterns and grounded local theorem matches."""
    target_kind = {"find_length":"length","find_angle":"angle_value"}.get(goal.kind,goal.kind)
    out = []
    for f in facts:
        scores = [cfg.theorem_premise_weight*float(f.kind in pre)*0.5 +
                  cfg.theorem_goal_weight*float(conclusion==target_kind)*0.5 for pre,conclusion in PATTERNS]
        for rule in rules:
            p = max((similarity(f,x) for x in rule.premises),default=0.)
            g = similarity(rule.conclusion,goal)
            scores.append(cfg.theorem_premise_weight*p+cfg.theorem_goal_weight*g)
        out.append(max(scores,default=0.0))
    return torch.tensor(out,device=device,dtype=torch.float32)


def conflict_edges(facts: list[Fact]) -> list[tuple[int,int,float]]:
    """Sparse Eq. (6) incompatibility graph over typed element pairs."""
    lookup = {f:i for i,f in enumerate(facts)}
    edges = []
    for i,f in enumerate(facts):
        if f.kind != "parallel":
            continue
        j = lookup.get(Fact("perpendicular",f.args))
        if j is not None:
            overlap = len(set(f.args)&set(facts[j].args))/(len(set(f.args)|set(facts[j].args))+EPS)
            edges.append((i,j,overlap))
    return edges


def conflict_terms(scores: torch.Tensor, edges: list[tuple[int,int,float]]) -> torch.Tensor:
    total = torch.zeros_like(scores)
    if edges:
        i,j,w = zip(*edges)
        i = torch.tensor(i,device=scores.device); j = torch.tensor(j,device=scores.device)
        cost = scores[i]*scores[j]*scores.new_tensor(w)
        total = total.index_add(0,i,cost).index_add(0,j,cost)
    return total


def select(facts: list[Fact], scores: torch.Tensor, q: torch.Tensor, keep: torch.Tensor,
           cfg: Config, use_conflict=True, use_selection=True) -> list[int]:
    """Optimize Eq. (7) exactly for small pools, otherwise by local subset search."""
    pool = keep.nonzero(as_tuple=True)[0].tolist()
    if not use_selection:
        return pool
    s = scores.detach().cpu().tolist(); rel = q.detach().cpu().tolist()
    weight = {i:cfg.confidence_weight*s[i]+cfg.relevance_weight*rel[i]-cfg.count_weight for i in pool}
    pool.sort(key=lambda i:(-weight[i],facts[i]))
    poolset = set(pool)
    penalties = {tuple(sorted((i,j))):cfg.conflict_weight*w*s[i]*s[j]
                 for i,j,w in conflict_edges(facts) if i in poolset and j in poolset} if use_conflict else {}
    def cost(i,j): return penalties.get(tuple(sorted((i,j))),0.0)
    def gain(i, chosen): return weight[i]-sum(cost(i,j) for j in chosen)
    def objective(chosen): return sum(weight[i] for i in chosen)-sum(cost(i,j) for i,j in combinations(chosen,2))
    if len(pool) <= cfg.exact_limit:
        best, value = [],0.0
        def visit(pos, chosen, score):
            nonlocal best,value
            if score > value+1e-12:
                best,value = chosen[:],score
            capacity = cfg.max_premises-len(chosen)
            if capacity <= 0 or pos >= len(pool): return
            optimistic = score+sum(max(weight[i],0.0) for i in pool[pos:pos+capacity])
            if optimistic <= value+1e-12: return
            i = pool[pos]
            delta = gain(i,chosen)
            if delta > 0: visit(pos+1,chosen+[i],score+delta)
            visit(pos+1,chosen,score)
        visit(0,[],0.)
        return sorted(best)
    chosen = []
    remaining = set(pool)
    while remaining and len(chosen)<cfg.max_premises:
        i = max(remaining,key=lambda j:(gain(j,chosen),-j))
        if gain(i,chosen)<=0: break
        chosen.append(i); remaining.remove(i)
    # Single deletion or exchange until no strict improvement remains.
    for _ in range(2*cfg.max_premises+1):
        value = objective(chosen)
        best,best_value = chosen,value
        for old in chosen:
            base = [i for i in chosen if i!=old]
            base_value = objective(base)
            if base_value>best_value+1e-12: best,best_value=base,base_value
            for new in sorted(remaining):
                candidate_value=base_value+gain(new,base)
                if candidate_value>best_value+1e-12: best,best_value=base+[new],candidate_value
        if best_value<=value+1e-12: break
        chosen=best; remaining=poolset-set(chosen)
    return sorted(chosen)


def dynamic_rules(facts: Iterable[Fact]) -> Iterable[Step]:
    """Instantiate equality, incidence, and numerical deductions from available facts."""
    ordered = sorted(set(facts))
    by_kind = {}
    for f in ordered: by_kind.setdefault(f.kind,[]).append(f)
    def step(name, pre, conclusion): return Step(name,tuple(sorted(set(pre))),conclusion)
    for kind in ("equal_length","equal_angle","parallel","perpendicular"):
        same = by_kind.get(kind,[])
        # Index by shared operand to avoid a dense all-pairs scan.
        index = {}
        for f in same:
            for a in f.args: index.setdefault(a,[]).append(f)
        for shared, rows in sorted(index.items()):
            for a,b in combinations(rows,2):
                rest = sorted((set(a.args)|set(b.args))-{shared})
                if len(rest)==2:
                    out = "parallel" if kind=="perpendicular" else kind
                    yield step("relation_transitivity",(a,b),Fact(out,tuple(rest)))
        if kind == "parallel":
            for b in by_kind.get("perpendicular",[]):
                for shared in b.args:
                    for a in index.get(shared,[]):
                        rest = sorted((set(a.args)|set(b.args))-{shared})
                        if len(rest)==2: yield step("parallel_perpendicular_transfer",(a,b),Fact("perpendicular",tuple(rest)))
    measures = {k:{} for k in ("length","angle_value")}
    for kind in measures:
        for f in by_kind.get(kind,[]): measures[kind].setdefault(f.args[0],[]).append(f)
    for kind,measure in (("equal_length","length"),("equal_angle","angle_value")):
        for rel in by_kind.get(kind,[]):
            for a,b in (rel.args,rel.args[::-1]):
                for f in measures[measure].get(a,[]):
                    yield step("equal_measure_transfer",(rel,f),Fact(measure,(b,f.args[1])))
    for rel in by_kind.get("perpendicular",[]):
        a,b=map(lambda x:set(x.split(":")),rel.args)
        shared=a&b
        if len(shared)==1:
            v=next(iter(shared)); u=next(iter(a-shared)); w=next(iter(b-shared))
            yield step("right_angle",(rel,),Fact("angle_value",(angle(u,v,w),"90")))
    for tri in by_kind.get("triangle",[]):
        a,b,c=tri.args
        angs=(angle(b,a,c),angle(a,b,c),angle(a,c,b))
        for i in range(3):
            j,k=(i+1)%3,(i+2)%3
            for x in measures["angle_value"].get(angs[j],[]):
                for y in measures["angle_value"].get(angs[k],[]):
                    z=180-float(x.args[1])-float(y.args[1])
                    if 0<z<180: yield step("triangle_angle_sum",(tri,x,y),Fact("angle_value",(angs[i],str(z))))
        for a,b,c in permutations(tri.args):
            if b>c: continue
            legs=(segment(a,b),segment(a,c)); hyp=segment(b,c)
            perp=Fact("perpendicular",legs)
            if perp not in ordered: continue
            sides=(*legs,hyp)
            for i in range(3):
                j,k=(i+1)%3,(i+2)%3
                for x in measures["length"].get(sides[j],[]):
                    for y in measures["length"].get(sides[k],[]):
                        v=float(x.args[1])**2; w=float(y.args[1])**2
                        squared=(v+w) if i==2 else (v-w if j==2 else w-v)
                        if squared>0: yield step("pythagorean",(tri,perp,x,y),Fact("length",(sides[i],str(sqrt(squared)))))
    for inc in by_kind.get("on_segment",[]):
        p,line=inc.args; a,b=line.split(":")
        if p in (a,b): continue
        sides=(segment(a,p),segment(p,b),line)
        for i in range(3):
            j,k=(i+1)%3,(i+2)%3
            for x in measures["length"].get(sides[j],[]):
                for y in measures["length"].get(sides[k],[]):
                    v,w=float(x.args[1]),float(y.args[1])
                    value=v+w if i==2 else (v-w if j==2 else w-v)
                    if value>0: yield step("segment_addition",(inc,x,y),Fact("length",(sides[i],str(value))))


def valid_step(step: Step, available: set[Fact], rules: tuple[Step,...], cfg: Config) -> bool:
    if not set(step.premises)<=available: return False
    if step in rules: return True
    # Replay the invoked rule with its own premises to verify its conclusion.
    return any(step==r for r in dynamic_rules(step.premises))


def check_proof(proof: Proof, selected: Iterable[Fact], known: Iterable[Fact], rules, cfg: Config) -> list[bool]:
    available=set(selected)|set(known)
    flags=[]
    for step in proof.steps:
        legal=valid_step(step,available,rules,cfg)
        flags.append(legal)
        if legal: available.add(step.conclusion)
    return flags


def proof_score(proof: Proof, scores: dict[Fact,float], cfg: Config) -> float:
    return sum(log(max(scores.get(f,1.0),EPS)) for f in sorted(proof.leaves))-cfg.path_penalty*len(proof.steps)


def proof_key(proof: Proof):
    return (tuple(sorted(proof.leaves)),tuple((s.rule,s.premises,s.conclusion) for s in proof.steps))


def solve(problem: Problem, selected: list[Fact], scores: dict[Fact,float], rules: tuple[Step,...], cfg: Config):
    """Bounded forward deduction with alternative proof paths and Eq. (8) ranking."""
    from itertools import product
    known=set(problem.known)
    paths={f:[Proof(frozenset(() if f in known else (f,)))] for f in sorted((set(selected)|known)-{problem.goal})}
    # Keep all supplied premises available; bound only additional deductions.
    fact_limit=max(cfg.max_facts,len(paths))
    expansions=0
    target_kind={"find_length":"length","find_angle":"angle_value"}.get(problem.goal.kind,problem.goal.kind)
    def targets(f):
        return f.kind==target_kind and (f.args[0]==problem.goal.args[0] if problem.goal.kind.startswith("find_") else f==problem.goal)
    for _ in range(cfg.max_steps):
        changed=False
        available=set(paths)
        deductions=list(r for r in rules if set(r.premises)<=available)
        deductions.extend(islice(dynamic_rules(available),cfg.rule_limit))
        deductions.sort(key=lambda r:(not targets(r.conclusion),r.conclusion in paths,r.rule,r.premises,r.conclusion))
        for r in deductions:
            if expansions>=cfg.proof_expansion_limit: break
            if r.conclusion in known or r.conclusion in r.premises: continue
            if r.conclusion not in paths and len(paths)>=fact_limit: continue
            for parts in islice(product(*(paths[p] for p in r.premises)),cfg.proof_beam**2):
                if expansions>=cfg.proof_expansion_limit: break
                expansions+=1
                steps=tuple(dict.fromkeys(s for part in parts for s in part.steps))
                if any(s.conclusion==r.conclusion for s in steps): continue
                if len(steps)+1>cfg.max_steps: continue
                proof=Proof(frozenset(f for part in parts for f in part.leaves),steps+(r,))
                bucket=paths.setdefault(r.conclusion,[])
                if proof in bucket: continue
                ranked=sorted(bucket+[proof],key=lambda p:(-proof_score(p,scores,cfg),len(p.steps),proof_key(p)))[:cfg.proof_beam]
                if ranked!=bucket: paths[r.conclusion]=ranked; changed=True
        if not changed or expansions>=cfg.proof_expansion_limit: break
    goal=problem.goal
    if goal.kind in ("find_length","find_angle"):
        kind="length" if goal.kind=="find_length" else "angle_value"
        outcomes={}
        for f,bucket in paths.items():
            if f.kind==kind and f.args[0]==canon_entity(goal.args[0]):
                value=float(f.args[1]); outcomes.setdefault(value,[]).extend(bucket)
    else:
        outcomes={True:paths[goal]} if goal in paths else {}
    return outcomes
