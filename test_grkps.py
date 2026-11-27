"""Regression checks for geometry, premise optimization, and proof legality."""
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import math
import random
import unittest

import torch

from data import Config, read_problem
from geometry import Fact, candidates, deviation, segment, angle, incompatible
from model import GRKPS, Metrics
from reasoning import (Proof, Step, check_proof, conflict_edges, select, solve, static_rules)
from run import demo_record, seed_everything
from verification import RelationVerifier


class GRKPSTests(unittest.TestCase):
    def setUp(self):
        seed_everything(42)
        self.cfg=Config()
        self.problem=read_problem(demo_record(),Path('.'),self.cfg)
        self.equal=Fact('equal_length',('A:B','A:C'))

    def test_canonical_relations(self):
        self.assertEqual(self.equal,Fact('equal_length',('C:A','B:A')))
        self.assertEqual(angle('C','B','A'),angle('A','B','C'))
        self.assertEqual(segment('C','A'),'A:C')

    def test_deviations(self):
        d=self.problem.diagram
        for f in [self.equal,Fact('parallel',('B:D','C:D')),Fact('perpendicular',('A:D','B:C')),
                  Fact('equal_angle',('A:B:C','A:C:B'))]:
            self.assertAlmostEqual(deviation(d,f),0.,places=6)
        self.assertAlmostEqual(deviation(d,Fact('parallel',('A:D','B:C'))),math.pi/2)

    def test_rotation_preserves_relations(self):
        facts=candidates(self.problem.diagram)
        aug=read_problem(demo_record(),Path('.'),self.cfg,True)
        for f in facts: self.assertAlmostEqual(deviation(self.problem.diagram,f),deviation(aug.diagram,f),places=6)

    def test_dual_gate(self):
        verifier=RelationVerifier(self.cfg)
        with torch.no_grad(): verifier.bias.fill_(10.)
        facts=[self.equal,Fact('perpendicular',('A:B','A:C'))]
        raw=torch.tensor([0.,.2]); mark=torch.ones(2); text=torch.ones(2)
        _,scores,keep=verifier(facts,raw,mark,text)
        self.assertTrue(bool((scores>.99).all())); self.assertEqual(keep.tolist(),[True,False])

    def test_subset_matches_exhaustive(self):
        facts=[Fact(k,('A:B','A:C')) for k in ('parallel','perpendicular','equal_length')]+[self.equal.__class__('equal_length',('B:D','C:D'))]
        cfg=replace(self.cfg,max_premises=2,conflict_weight=5.)
        scores=torch.tensor([.95,.94,.8,.75]); q=torch.tensor([.3,.8,.5,.2]); keep=torch.ones(4,dtype=torch.bool)
        edges=conflict_edges(facts)
        def objective(ids):
            return sum(cfg.confidence_weight*float(scores[i])+cfg.relevance_weight*float(q[i])-cfg.count_weight for i in ids)-sum(cfg.conflict_weight*w*float(scores[i])*float(scores[j]) for i,j,w in edges if i in ids and j in ids)
        best=max(objective(s) for n in range(3) for s in combinations(range(4),n))
        self.assertAlmostEqual(objective(select(facts,scores,q,keep,cfg)),best,places=6)

    def test_symbolic_measure_transfer(self):
        rules=static_rules(self.problem)
        out=solve(self.problem,[self.equal],{self.equal:.9},rules,self.cfg)
        proof=out[5.0][0]
        self.assertTrue(proof.steps); self.assertTrue(all(check_proof(proof,[self.equal],self.problem.known,rules,self.cfg)))
        self.assertFalse(solve(self.problem,[],{},rules,self.cfg))

    def test_median_proof(self):
        p=replace(self.problem,known=(Fact('triangle',('A','B','C')),Fact('on_segment',('D','B:C'))),
                  goal=Fact('perpendicular',('A:D','B:C')),options=(),answer_index=None)
        halves=Fact('equal_length',('B:D','C:D')); selected=[self.equal,halves]
        rules=static_rules(p); out=solve(p,selected,{self.equal:.9,halves:.9},rules,self.cfg)
        self.assertIn(True,out); self.assertTrue(all(check_proof(out[True][0],selected,p.known,rules,self.cfg)))

    def test_illegal_step_cannot_support_later_steps(self):
        fake=Fact('length',('A:C','8')); final=Fact('length',('A:B','8'))
        a=Step('equal_measure_transfer',(self.equal,Fact('length',('A:B','5'))),fake)
        b=Step('equal_measure_transfer',(self.equal,fake),final)
        proof=Proof(frozenset((self.equal,)),(a,b))
        self.assertEqual(check_proof(proof,[self.equal],self.problem.known,static_rules(self.problem),self.cfg),[False,False])

    def test_model_backward(self):
        model=GRKPS(self.cfg,'compact')
        result=model(self.problem,supervise=True)
        self.assertTrue(torch.isfinite(result.losses['total']))
        result.losses['total'].backward()
        self.assertTrue(torch.isfinite(model.verifier.weights.grad).all())
        self.assertGreater(float(model.verifier.weights.grad.abs().sum()),0)

    def test_empty_pool(self):
        p=replace(self.problem,diagram=replace(self.problem.diagram,segments=(),angles=()))
        model=GRKPS(self.cfg,'compact'); result=model(p,supervise=True)
        self.assertEqual(result.selected,[]); self.assertIsNone(result.prediction)
        result.losses['total'].backward()
        metrics=Metrics(); metrics.update(p,result)
        self.assertEqual(metrics.report()['AA']['percent'],0.)
        self.assertIsNone(metrics.report()['RSLR']['percent'])

    def test_target_is_not_a_given_premise(self):
        goal=Fact('perpendicular',('A:D','B:C'))
        p=replace(self.problem,goal=goal,known=(),answer_index=None,options=())
        self.assertFalse(solve(p,[goal],{goal:1.},(),self.cfg))
        result=GRKPS(self.cfg,'compact')(p)
        self.assertNotIn(goal,result.selected)

    def test_pythagorean_and_angle_sum(self):
        tri=Fact('triangle',('A','B','C'))
        perp=Fact('perpendicular',('A:B','A:C'))
        p=replace(self.problem,known=(tri,Fact('length',('A:B','3')),Fact('length',('A:C','4'))),
                  goal=Fact('find_length',('B:C',)))
        rules=static_rules(p); out=solve(p,[perp],{perp:.95},rules,self.cfg)
        self.assertIn(5.,out); self.assertTrue(all(check_proof(out[5.][0],[perp],p.known,rules,self.cfg)))
        p=replace(p,known=(tri,Fact('angle_value',('A:B:C','30'))),goal=Fact('find_angle',('A:C:B',)))
        rules=static_rules(p); out=solve(p,[perp],{perp:.95},rules,self.cfg)
        self.assertIn(60.,out); self.assertTrue(all(check_proof(out[60.][0],[perp],p.known,rules,self.cfg)))

    def test_aspect_ratio_and_filtered_marks(self):
        row=demo_record(); row['image_size']=[1024,512]
        row['marks'].append({'kind':'equal_length','box':[0,0,1,1],'confidence':.1,'id':'weak'})
        p=read_problem(row,Path('.'),self.cfg)
        self.assertAlmostEqual(deviation(p.diagram,self.equal),0.,places=6)
        self.assertAlmostEqual(deviation(p.diagram,Fact('perpendicular',('A:D','B:C'))),0.,places=6)
        self.assertNotIn('mark/weak',p.diagram.element_ids())

    def test_configuration_validation(self):
        with self.assertRaises(ValueError): replace(self.cfg,semantic_temperature=0.)
        with self.assertRaises(ValueError): replace(self.cfg,relation_threshold=1.1)

    def test_ablation_interfaces(self):
        for ablation in ('full','baseline','no_grv','no_sa','no_cp','no_kps'):
            model=GRKPS(self.cfg,'compact',ablation=ablation).eval()
            with torch.inference_mode(): result=model(self.problem)
            self.assertEqual(len(result.facts),len(result.scores))
            self.assertTrue(all(result.legality))
            if ablation in ('baseline','no_grv'): self.assertTrue(bool(result.keep.all()))
            if ablation in ('baseline','no_kps'): self.assertEqual(len(result.selected),int(result.keep.sum()))

    def test_randomized_subset_objectives(self):
        rng=random.Random(25)
        facts=[Fact(k,pair) for pair in [('A:B','A:C'),('A:D','B:C'),('B:D','C:D')]
               for k in ('parallel','perpendicular','equal_length')]
        for _ in range(15):
            cfg=replace(self.cfg,max_premises=4,conflict_weight=rng.uniform(0,6))
            scores=torch.tensor([rng.random() for f in facts]); q=torch.tensor([rng.random() for f in facts]); keep=torch.ones(len(facts),dtype=torch.bool)
            def objective(ids):
                return sum(cfg.confidence_weight*float(scores[i])+cfg.relevance_weight*float(q[i])-cfg.count_weight for i in ids)-sum(cfg.conflict_weight*w*float(scores[i])*float(scores[j]) for i,j,w in conflict_edges(facts) if i in ids and j in ids)
            optimum=max(objective(ids) for n in range(5) for ids in combinations(range(len(facts)),n))
            actual=select(facts,scores,q,keep,cfg)
            self.assertAlmostEqual(objective(actual),optimum,places=6)
            approximate=select(facts,scores,q,keep,replace(cfg,exact_limit=0))
            self.assertLessEqual(len(approximate),4)
            self.assertGreaterEqual(objective(approximate),-1e-9)

    def test_checkpoint_training_and_evaluation(self):
        import argparse
        import contextlib
        import io
        import json
        import tempfile
        from run import train, test
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ('train','val','test'):
                row=demo_record(); row['id']=name; row['group']=name
                (root/f'{name}.jsonl').write_text(json.dumps(row)+'\n')
            (root/'config.json').write_text(json.dumps({'epochs':1,'batch_size':1}))
            args=argparse.Namespace(config=str(root/'config.json'),train=str(root/'train.jsonl'),val=str(root/'val.jsonl'),
                                    output=str(root/'run'),backend='compact',text_model='bert-base-chinese',
                                    no_pretrained=True,ablation='full',device='cpu',allow_shared_diagrams=False)
            with contextlib.redirect_stdout(io.StringIO()): train(args)
            checkpoint=root/'run'/'best.pt'; self.assertTrue(checkpoint.is_file())
            args=argparse.Namespace(checkpoint=str(checkpoint),test=str(root/'test.jsonl'),
                                    predictions=str(root/'predictions.jsonl'),device='cpu',allow_shared_diagrams=False)
            with contextlib.redirect_stdout(io.StringIO()) as out: test(args)
            report=json.loads(out.getvalue()); self.assertEqual(report['AA']['denominator'],1)
            row=json.loads((root/'predictions.jsonl').read_text()); self.assertEqual(row['id'],'test')
            args.test=str(root/'train.jsonl')
            with self.assertRaises(ValueError): test(args)

    def test_midpoint_and_input_schema(self):
        mid=Fact('midpoint',('D','B:C'))
        p=replace(self.problem,known=(mid,),goal=Fact('equal_length',('B:D','C:D')),
                  answer_index=None,options=())
        rules=static_rules(p); out=solve(p,[],{},rules,self.cfg)
        self.assertIn(True,out); self.assertTrue(all(check_proof(out[True][0],[],p.known,rules,self.cfg)))
        with self.assertRaises(ValueError): Fact('perpendicular',('A:B','B:A'))
        with self.assertRaises(ValueError): Fact('length',('A:B:C','5'))


if __name__=='__main__': unittest.main()
