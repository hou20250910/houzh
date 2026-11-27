"""Multimodal evidence attribution and dual-gate relation verification."""
from __future__ import annotations

import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from data import Config, Problem
from geometry import Fact, RELATIONS, deviation, mark_evidence


class EvidenceEncoder(nn.Module):
    """Encode relation regions and textual entities in a shared feature space.

    The geometric element parser supplies region proposals and element identities.
    The compact backend supports CPU checks without external model weights.
    """

    def __init__(self, cfg: Config, backend: str, text_model: str, pretrained: bool = True):
        super().__init__()
        self.cfg, self.backend = cfg, backend
        d = cfg.embedding_dim
        self.names = nn.Embedding(8192, d)
        self.types = nn.Embedding(len(RELATIONS), d)
        self.geometry = nn.Sequential(nn.Linear(6, d), nn.ReLU(), nn.Linear(d,d))
        self.dropout = nn.Dropout(cfg.dropout)
        if backend == "multimodal":
            from torchvision.models import resnet50, ResNet50_Weights
            from transformers import AutoModel, AutoTokenizer
            network = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            self.vision = nn.Sequential(*list(network.children())[:-2])
            self.visual_projection = nn.Linear(2048,d)
            self.tokenizer = AutoTokenizer.from_pretrained(text_model)
            self.language = AutoModel.from_pretrained(text_model)
            self.language_projection = nn.Linear(self.language.config.hidden_size,d)
        elif backend != "compact":
            raise ValueError(f"Unknown feature backend: {backend}")

    @property
    def device(self):
        return self.names.weight.device

    def name_features(self, names: list[str]) -> torch.Tensor:
        # Stable token indices are independent of Python's randomized hash seed.
        rows = []
        for name in names:
            tokens = [name] + name.replace(":", " ").split()
            ids = [int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") % 8192 for t in tokens]
            rows.append(self.names(torch.tensor(ids,device=self.device)).mean(0))
        return torch.stack(rows) if rows else self.names.weight.new_empty((0,self.cfg.embedding_dim))

    def forward(self, problem: Problem, facts: list[Fact], deviations: torch.Tensor) -> torch.Tensor:
        if not facts:
            return self.names.weight.new_empty((0,))
        if not problem.text_entities:
            return self.names.weight.new_zeros(len(facts))
        diagram = problem.diagram
        entities = sorted({e for f in facts for e in f.args})
        idx = {e:i for i,e in enumerate(entities)}
        boxes = torch.tensor([diagram.box((e,)) for e in entities], dtype=torch.float32,device=self.device)
        embedding = self.name_features(entities)
        text_embedding = self.name_features(list(problem.text_entities))
        if self.backend == "multimodal":
            if problem.image is None:
                raise ValueError("The multimodal backend requires a diagram image.")
            from torchvision.transforms.functional import to_tensor, normalize
            from torchvision.ops import roi_align
            x = normalize(to_tensor(problem.image),[.485,.456,.406],[.229,.224,.225]).to(self.device)
            fmap = self.vision(x.unsqueeze(0))
            # ROI coordinates are expressed in feature-map pixels.
            limits = boxes.clamp(0,1) * boxes.new_tensor([fmap.shape[-1],fmap.shape[-2]]*2)
            limits[:,2:] = torch.maximum(limits[:,2:], limits[:,:2]+1e-4)
            visual = roi_align(fmap,[limits],output_size=(1,1),spatial_scale=1.0,aligned=True).flatten(1)
            embedding = embedding + self.visual_projection(visual)
            encoded = self.tokenizer([problem.text]*len(problem.text_entities),list(problem.text_entities),
                                     padding=True,truncation=True,max_length=self.cfg.text_length,return_tensors="pt")
            encoded = {k:v.to(self.device) for k,v in encoded.items()}
            hidden = self.language(**encoded).last_hidden_state
            mask = encoded["attention_mask"]
            if "token_type_ids" in encoded:
                mask = mask * (encoded["token_type_ids"] == 1)
            pooled = (hidden*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
            text_embedding = text_embedding + self.language_projection(pooled)
        # Temperature-controlled entity attribution over geometric element proposals.
        v, u = F.normalize(embedding,dim=-1), F.normalize(text_embedding,dim=-1)
        attention = torch.softmax((u@v.T)/self.cfg.semantic_temperature,dim=-1)
        attributed = F.normalize(text_embedding + attention@embedding,dim=-1)
        a = torch.tensor([idx[f.args[0]] for f in facts],device=self.device)
        b = torch.tensor([idx[f.args[1]] for f in facts],device=self.device)
        types = torch.tensor([RELATIONS.index(f.kind) for f in facts],device=self.device)
        region = torch.cat((torch.minimum(boxes[a,:2],boxes[b,:2]),torch.maximum(boxes[a,2:],boxes[b,2:])),dim=-1)
        features = torch.cat((region,deviations.unsqueeze(-1),torch.ones_like(deviations).unsqueeze(-1)),dim=-1)
        relation = (embedding[a]+embedding[b])/2 + self.types(types) + self.geometry(features)
        similarity = F.normalize(self.dropout(relation),dim=-1)@attributed.T
        return similarity.max(dim=-1).values


class RelationVerifier(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.weights = nn.Parameter(torch.tensor([cfg.measurement_weight,cfg.mark_weight,cfg.text_weight]))
        self.bias = nn.Parameter(torch.zeros(len(RELATIONS)))

    def measure(self, problem: Problem, facts: list[Fact]) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.weights.device
        raw = torch.tensor([deviation(problem.diagram,f) for f in facts],device=device,dtype=torch.float32)
        marks = torch.tensor([mark_evidence(problem.diagram,f,self.cfg.mark_threshold) for f in facts],device=device,dtype=torch.float32)
        return raw, marks

    def forward(self, facts: list[Fact], raw: torch.Tensor, marks: torch.Tensor,
                text: torch.Tensor, use_semantic: bool = True, use_verification: bool = True):
        # Eq. (3): normalized deviation maps through a temperature-controlled decay.
        geometric = torch.exp(-raw/self.cfg.deviation_temperature)
        if not use_semantic:
            text = torch.zeros_like(text)
        features = torch.stack((geometric,marks,text),dim=-1)
        kinds = torch.tensor([RELATIONS.index(f.kind) for f in facts],device=raw.device,dtype=torch.long)
        logits = features@self.weights + self.bias[kinds]
        scores = logits.sigmoid()
        # Eq. (4): the raw deviation is checked independently of confidence.
        keep = (scores >= self.cfg.relation_threshold) & (raw <= self.cfg.deviation_threshold)
        if not use_verification:
            keep = torch.ones_like(keep)
        return logits, scores, keep
