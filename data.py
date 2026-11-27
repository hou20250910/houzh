"""Structured diagram-text records, filtering, and geometry-preserving transforms."""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageEnhance, ImageDraw, ImageOps
from torch.utils.data import Dataset

from geometry import Diagram, Fact, Mark, RELATIONS, angle, canon_entity, segment


@dataclass(frozen=True)
class Config:
    image_size: int = 512
    text_length: int = 128
    batch_size: int = 16
    epochs: int = 100
    dropout: float = 0.20
    lr: float = 1e-4
    min_lr: float = 1e-6
    warmup_epochs: int = 5
    weight_decay: float = 0.01
    rotation: float = 5.0
    brightness: float = 0.15
    line_noise: float = 0.20
    max_points: int = 50
    max_lines: int = 40
    max_circles: int = 10
    max_angles: int = 80
    element_threshold: float = 0.50
    mark_threshold: float = 0.50
    deviation_temperature: float = 0.05
    measurement_weight: float = 1.0
    mark_weight: float = 0.30
    text_weight: float = 0.20
    relation_threshold: float = 0.60
    deviation_threshold: float = 0.08
    semantic_temperature: float = 0.07
    confidence_weight: float = 1.0
    relevance_weight: float = 0.50
    conflict_weight: float = 0.40
    count_weight: float = 0.10
    max_premises: int = 12
    selection_conflict_weight: float = 0.40
    premise_loss_weight: float = 1.0
    answer_loss_weight: float = 1.0
    legality_weight: float = 0.50
    max_steps: int = 20
    path_penalty: float = 0.05
    # Implementation-specific settings not fixed by the manuscript.
    theorem_premise_weight: float = 0.5
    theorem_goal_weight: float = 0.5
    l2_weight: float = 0.0
    embedding_dim: int = 128
    exact_limit: int = 16
    proof_beam: int = 4
    max_facts: int = 4000
    rule_limit: int = 4000
    proof_expansion_limit: int = 6000

    def __post_init__(self):
        positive = (self.image_size, self.text_length, self.batch_size, self.epochs,
                    self.max_points, self.max_lines, self.max_circles, self.max_angles,
                    self.deviation_temperature, self.semantic_temperature, self.max_steps,
                    self.proof_beam, self.max_facts, self.rule_limit, self.proof_expansion_limit, self.lr, self.min_lr)
        if any(x <= 0 for x in positive) or self.min_lr > self.lr:
            raise ValueError("Invalid positive configuration parameter.")
        if any(not 0 <= x <= 1 for x in (self.element_threshold,self.mark_threshold,
                    self.relation_threshold,self.dropout,self.line_noise)):
            raise ValueError("Probability parameters must lie in [0, 1].")
        if min(self.max_premises,self.exact_limit,self.deviation_threshold,self.conflict_weight,
               self.count_weight,self.selection_conflict_weight,self.path_penalty,self.l2_weight) < 0:
            raise ValueError("Penalties and capacities must be nonnegative.")


@dataclass(frozen=True)
class Problem:
    uid: str
    diagram: Diagram
    text: str
    text_entities: tuple[str, ...]
    known: tuple[Fact, ...]
    goal: Fact
    options: tuple[float, ...] = ()
    answer_index: Optional[int] = None
    gold_relations: Optional[frozenset[Fact]] = None
    gold_premises: Optional[frozenset[Fact]] = None
    gold_elements: Optional[frozenset[str]] = None
    image: Optional[Image.Image] = None
    group: str = ""


def _rank(items, limit, threshold):
    return [item for item in sorted(items, key=lambda x: (-float(x.get("confidence", 1.0)), str(x)))
            if float(item.get("confidence", 1.0)) >= threshold][:limit]


def read_problem(row: dict, root: Path, cfg: Config, augment: bool = False) -> Problem:
    """Read coordinates in pixels and preserve their Euclidean aspect ratio."""
    image = None
    if row.get("image"):
        with Image.open(root / row["image"]) as source:
            image = source.convert("RGB")
        w, h = image.size
        if "image_size" in row and tuple(row["image_size"]) != (w, h):
            raise ValueError("Declared image dimensions differ from the image.")
    else:
        w, h = row["image_size"]
    if min(w, h) <= 0:
        raise ValueError("Image dimensions must be positive.")
    scale = max(w, h)
    px, py = (scale-w)/2, (scale-h)/2
    degrees = random.uniform(-cfg.rotation, cfg.rotation) if augment else 0.0
    theta = math.radians(degrees)
    # PIL positive rotation is counterclockwise in image coordinates.
    def transform(x, y):
        x, y = (float(x)+px)/scale-0.5, (float(y)+py)/scale-0.5
        return (0.5+math.cos(theta)*x+math.sin(theta)*y,
                0.5-math.sin(theta)*x+math.cos(theta)*y)
    pts = _rank(row["points"], cfg.max_points, cfg.element_threshold)
    points = {p["id"]: transform(*p["xy"]) for p in pts}
    if len(points) != len(pts) or any(":" in p for p in points):
        raise ValueError("Point identifiers must be unique and contain no colon.")
    if any(not all(math.isfinite(x) for x in xy) for xy in points.values()):
        raise ValueError("Non-finite point coordinates.")
    def valid(items, count, canonical, limit):
        valid_items = [e for e in items if len(e["points"]) == count
                       and len(set(e["points"])) == count and set(e["points"]) <= points.keys()]
        ranked = _rank(valid_items, limit, cfg.element_threshold)
        return tuple(sorted({canonical(*e["points"]) for e in ranked}))
    lines = valid(row.get("segments", []), 2, segment, cfg.max_lines)
    angles = valid(row.get("angles", []), 3, angle, cfg.max_angles)
    circles = tuple(sorted(c["id"] for c in _rank(row.get("circles", []), cfg.max_circles, cfg.element_threshold)))
    marks = []
    for i, m in enumerate(row.get("marks", [])):
        if float(m.get("confidence", 1.0)) < cfg.mark_threshold:
            continue
        x0, y0, x1, y1 = m["box"]
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Invalid mark bounding box.")
        corners = [transform(x, y) for x in (x0,x1) for y in (y0,y1)]
        xs, ys = zip(*corners)
        marks.append(Mark(m["kind"], (min(xs),min(ys),max(xs),max(ys)),
                          float(m.get("confidence", 1.0)), tuple(m.get("operands", [])), str(m.get("id", i))))
    if image is not None:
        # Padding and isotropic scaling keep length ratios and angles unchanged.
        image = ImageOps.pad(image, (cfg.image_size, cfg.image_size), color="white")
        if augment:
            image = image.rotate(degrees, resample=Image.Resampling.BILINEAR, fillcolor="white")
            image = ImageEnhance.Brightness(image).enhance(1+random.uniform(-cfg.brightness, cfg.brightness))
            if random.random() < cfg.line_noise:
                # Photometric fine-line noise leaves coordinate supervision unchanged.
                draw = ImageDraw.Draw(image)
                x, y = random.randrange(cfg.image_size), random.randrange(cfg.image_size)
                draw.line((x,y,min(x+8,cfg.image_size-1),y), fill=(225,225,225), width=1)
    def labels(key):
        return frozenset(map(Fact.from_json, row[key])) if key in row else None
    known = tuple(map(Fact.from_json, row.get("known", [])))
    if any(f.kind in RELATIONS for f in known):
        raise ValueError("Four-type relations must pass verification, not the trusted fact channel.")
    goal = Fact.from_json(row["goal"])
    if goal in known:
        raise ValueError("The proof goal cannot appear among trusted input facts.")
    options = tuple(float(x) for x in row.get("options", []))
    if any(not math.isfinite(x) for x in options) or len(set(options)) != len(options):
        raise ValueError("Options must be finite and unique.")
    answer = row.get("answer_index")
    if answer is not None and not 0 <= int(answer) < len(options):
        raise ValueError("Answer index is outside the option list.")
    if goal.kind in ("find_length", "find_angle") and len(goal.args) != 1:
        raise ValueError("A numeric goal requires exactly one entity.")
    return Problem(str(row["id"]), Diagram(points,lines,angles,circles,tuple(marks)),
                   row.get("text", ""), tuple(row.get("text_entities", [])), known, goal, options,
                   int(answer) if answer is not None else None, labels("gold_relations"),
                   labels("gold_premises"), frozenset(row["gold_elements"]) if "gold_elements" in row else None,
                   image, str(row.get("group", row["id"])))


class GeometryDataset(Dataset):
    def __init__(self, manifest: str | Path, cfg: Config, augment: bool = False):
        self.manifest = Path(manifest)
        self.cfg = cfg
        self.augment = augment
        self.rows = [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not self.rows or len({str(r["id"]) for r in self.rows}) != len(self.rows):
            raise ValueError("Manifest must be nonempty and contain unique problem IDs.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return read_problem(self.rows[index], self.manifest.parent, self.cfg, self.augment)

    @property
    def groups(self):
        return {str(r.get("group", r["id"])) for r in self.rows}


def collate_problems(samples):
    return samples
