"""Typed geometric entities and relation measurements (Eqs. 1–4)."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import atan2, hypot, isfinite, pi
from typing import Iterable

RELATIONS = ("parallel", "perpendicular", "equal_length", "equal_angle")
EPS = 1e-8
Box = tuple[float, float, float, float]


def segment(a: str, b: str) -> str:
    if a == b:
        raise ValueError("A segment requires distinct endpoints.")
    return ":".join(sorted((a, b)))


def angle(a: str, b: str, c: str) -> str:
    if len({a, b, c}) != 3:
        raise ValueError("An angle requires three distinct points.")
    a, c = sorted((a, c))
    return ":".join((a, b, c))


def canon_entity(value: str) -> str:
    parts = value.split(":")
    if len(parts) == 2:
        return segment(*parts)
    if len(parts) == 3:
        return angle(*parts)
    return value


@dataclass(frozen=True, order=True)
class Fact:
    kind: str
    args: tuple[str, ...]

    def __post_init__(self) -> None:
        args = tuple(str(x) for x in self.args)
        if self.kind in RELATIONS:
            if len(args) != 2:
                raise ValueError("A binary relation requires two operands.")
            args = tuple(sorted(map(canon_entity, args)))
            count = 3 if self.kind == "equal_angle" else 2
            if args[0] == args[1] or any(len(x.split(":")) != count for x in args):
                raise ValueError(f"Invalid operands for {self.kind}: {args}")
        elif self.kind in ("length", "angle_value"):
            if len(args) != 2 or not isfinite(float(args[1])):
                raise ValueError("A measurement requires an entity and a finite value.")
            value = float(args[1])
            if (self.kind == "length" and value <= 0) or (self.kind == "angle_value" and not 0 <= value <= 180):
                raise ValueError("Invalid geometric measurement.")
            entity = canon_entity(args[0])
            if len(entity.split(":")) != (2 if self.kind == "length" else 3):
                raise ValueError("Measurement entity has the wrong arity.")
            args = (entity, format(value, ".10g"))
        elif self.kind in ("on_segment", "midpoint"):
            if len(args) != 2:
                raise ValueError("Incidence requires a point and a segment.")
            args = (args[0], canon_entity(args[1]))
            if ":" in args[0] or len(args[1].split(":")) != 2 or args[0] in args[1].split(":"):
                raise ValueError("Incidence requires an interior point and a nondegenerate segment.")
        elif self.kind == "triangle":
            if len(set(args)) != 3 or len(args) != 3:
                raise ValueError("A triangle requires three distinct vertices.")
            args = tuple(sorted(args))
        elif self.kind in ("find_length", "find_angle"):
            count = 2 if self.kind == "find_length" else 3
            if len(args) != 1 or len(args[0].split(":")) != count:
                raise ValueError("Numeric goal has the wrong entity arity.")
            args = (canon_entity(args[0]),)
        else:
            raise ValueError(f"Unsupported fact type: {self.kind}")
        object.__setattr__(self, "args", args)

    @classmethod
    def from_json(cls, item: dict) -> Fact:
        return cls(item["kind"], tuple(item["args"]))

    def to_json(self) -> dict:
        return {"kind": self.kind, "args": list(self.args)}


@dataclass(frozen=True)
class Mark:
    kind: str
    box: Box
    confidence: float = 1.0
    operands: tuple[str, ...] = ()
    uid: str = ""


@dataclass(frozen=True)
class Diagram:
    points: dict[str, tuple[float, float]]
    segments: tuple[str, ...]
    angles: tuple[str, ...]
    circles: tuple[str, ...] = ()
    marks: tuple[Mark, ...] = ()
    point_scores: dict[str, float] | None = None
    element_scores: dict[str, float] | None = None

    def vector(self, entity: str) -> tuple[float, float]:
        a, b = entity.split(":")
        x, y = self.points[a]
        u, v = self.points[b]
        if hypot(u-x, v-y) <= EPS:
            raise ValueError(f"Degenerate segment: {entity}")
        return u-x, v-y

    def angle_value(self, entity: str) -> float:
        a, b, c = entity.split(":")
        x, y = self.points[b]
        u, v = self.points[a][0]-x, self.points[a][1]-y
        w, z = self.points[c][0]-x, self.points[c][1]-y
        if min(hypot(u, v), hypot(w, z)) <= EPS:
            raise ValueError(f"Degenerate angle: {entity}")
        return abs(atan2(u*z-v*w, u*w+v*z))

    def box(self, entities: Iterable[str]) -> Box:
        names = {p for entity in entities for p in entity.split(":")}
        pts = [self.points[p] for p in names]
        xs, ys = zip(*pts)
        pad = 0.0125
        return (min(xs)-pad, min(ys)-pad, max(xs)+pad, max(ys)+pad)

    def element_ids(self) -> set[str]:
        return ({"point/"+p for p in self.points} | {"segment/"+s for s in self.segments}
                | {"angle/"+a for a in self.angles} | {"circle/"+c for c in self.circles}
                | {"mark/"+m.uid for m in self.marks if m.uid})


def deviation(diagram: Diagram, fact: Fact) -> float:
    """Return Eq. (2) deviation; direction angles are undirected."""
    a, b = fact.args
    if fact.kind == "equal_angle":
        return abs(diagram.angle_value(a)-diagram.angle_value(b))/pi
    u, v = diagram.vector(a), diagram.vector(b)
    if fact.kind == "equal_length":
        x, y = hypot(*u), hypot(*v)
        return abs(x-y)/(max(x, y)+EPS)
    x, y = atan2(u[1], u[0]) % pi, atan2(v[1], v[0]) % pi
    gap = abs(x-y)
    if fact.kind == "parallel":
        return min(gap, pi-gap)
    if fact.kind == "perpendicular":
        return abs(gap-pi/2)
    raise ValueError(f"Unsupported relation: {fact.kind}")


def candidates(diagram: Diagram) -> list[Fact]:
    """Enumerate structurally valid typed pairs without using target labels."""
    lines = []
    for s in sorted(set(diagram.segments)):
        try:
            diagram.vector(s)
            lines.append(s)
        except ValueError:
            continue
    angles = []
    for a in sorted(set(diagram.angles)):
        try:
            diagram.angle_value(a)
            angles.append(a)
        except ValueError:
            continue
    return sorted([Fact(k, pair) for pair in combinations(lines, 2) for k in RELATIONS[:3]]
                  + [Fact("equal_angle", pair) for pair in combinations(angles, 2)])


def iou(a: Box, b: Box) -> float:
    area = lambda q: max(q[2]-q[0], 0.0)*max(q[3]-q[1], 0.0)
    overlap = max(0.0, min(a[2], b[2])-max(a[0], b[0]))*max(0.0, min(a[3], b[3])-max(a[1], b[1]))
    return overlap/(area(a)+area(b)-overlap+EPS)


def mark_evidence(diagram: Diagram, fact: Fact, threshold: float) -> float:
    region = diagram.box(fact.args)
    return max((iou(region, m.box) for m in diagram.marks
                if m.kind == fact.kind and m.confidence >= threshold
                and (not m.operands or tuple(sorted(map(canon_entity, m.operands))) == fact.args)), default=0.0)


def incompatible(a: Fact, b: Fact) -> bool:
    """Recognize sound local contradictions without assuming a drawing is exact."""
    if {a.kind, b.kind} == {"parallel", "perpendicular"}:
        return a.args == b.args
    if a.kind == b.kind and a.kind in ("length", "angle_value"):
        return a.args[0] == b.args[0] and abs(float(a.args[1])-float(b.args[1])) > 1e-7
    return False
