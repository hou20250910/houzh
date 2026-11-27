<div align="center">

# GRKPS

### Visual-Symbolic Geometry Reasoning with Relation Verification and Conflict-Aware Premise Selection

**Zhihui Hou · Yaxu Peng · Xiaofei Zhang**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C?logo=pytorch&logoColor=white)
![Task](https://img.shields.io/badge/Task-Plane%20Geometry%20Reasoning-536DFE)

[Overview](#-overview) · [Installation](#-installation) · [Data](#-data) · [Training](#-training-and-evaluation) · [Validation](#-validation-and-scope)

</div>

---

## 🔍 Overview

GRKPS (Geometric Relation Verification and Key Premise Selection) connects visual evidence with symbolic geometry reasoning. It estimates the reliability of candidate parallel, perpendicular, equal-length, and equal-angle relations before they enter proof search. The selected premises balance relation confidence, theorem relevance, logical incompatibility, and subset size.

```mermaid
flowchart LR
    A[Diagram and problem text] --> B[Structured element proposals]
    B --> C[Typed relation candidates]
    C --> D[Geometric measurements]
    C --> E[Mark evidence]
    C --> F[Visual-text attribution]
    D --> G[Relation confidence]
    E --> G
    F --> G
    G --> H[Dual-gate verification]
    H --> I[Conflict-aware premise selection]
    J[Theorem patterns and target] --> I
    I --> K[Bounded symbolic search]
    K --> L[Answer and checked proof]
```

The implementation separates candidate measurement, evidence attribution, premise optimization, and proof verification. Each prediction retains the candidate confidences, geometric deviations, verified relations, selected premises, and ordered deduction steps for inspection.

## 🧩 Repository structure

```text
GRKPS/
├── geometry.py       # Typed geometry, candidate relations, deviations, and marks
├── data.py           # Manifest schema, preprocessing, and experiment configuration
├── verification.py   # ResNet-50/BERT features, semantic attribution, dual gates
├── reasoning.py      # Theorem matching, conflict costs, subset and proof search
├── model.py          # Integrated GRKPS, loss functions, and diagnostic metrics
├── run.py            # Training, checkpointing, evaluation, and demonstration
├── test_grkps.py      # Geometry, optimization, reasoning, and integration tests
├── requirements.txt  # Dependency versions aligned with the manuscript environment
└── README.md
```

### Method correspondence

| Manuscript | Implementation | Operation |
|:--|:--|:--|
| Eq. (1) | `geometry.candidates` | Enumerate typed, nondegenerate element pairs |
| Eq. (2) | `geometry.deviation` | Direction, right-angle, length-ratio, and angle deviations |
| Eq. (3) | `EvidenceEncoder`, `RelationVerifier` | Region overlap, textual cosine evidence, and learned confidence |
| Eq. (4) | `RelationVerifier.forward` | Independent confidence and geometric-deviation gates |
| Eq. (5) | `reasoning.relevance` | Maximum weighted antecedent and target matching |
| Eq. (6) | `conflict_edges`, `conflict_terms` | Sparse pairwise incompatibility weighted by overlap and confidence |
| Eq. (7) | `reasoning.select` | Cardinality-constrained subset optimization |
| Eq. (8) | `reasoning.solve`, `proof_score` | Confidence-weighted, length-penalized proof search |
| Eq. (9) | `GRKPS.forward` | Binary relation and premise supervision |
| Eq. (10) | `GRKPS.forward`, `check_proof` | Answer loss, sequential legality checks, and combined objective |

In Eq. (3), the temperature-controlled measurement feature is `exp(-d / tau_r)`, a concrete choice of normalized deviation mapping. The raw Eq. (2) deviations are retained for the second gate. In Eq. (7), small pools are optimized by branch-and-bound; larger pools use greedy marginal gains followed by deletion and exchange. Proof ranking uses the logarithms of distinct visual premise confidences and a step-count penalty. Trusted structural facts have unit confidence. Numerical values are deduced from formal facts, never inferred from the drawing's pixel lengths.

## ⚙️ Installation

The manuscript specifies Python 3.10.13, PyTorch 2.1.2, CUDA 12.1, and an RTX 4070 Ti. The following commands target the corresponding CUDA environment:

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

For CPU installations, replace `cu121` with `cpu`. The multimodal backend uses ImageNet-pretrained ResNet-50 and `bert-base-chinese`. On first use, the pretrained weights must be accessible through the installed libraries or local cache. Set `--text-model` to a local BERT directory for offline use.

### Quick start

```bash
python run.py --device cpu demo
python -m unittest -v test_grkps
```

The demonstration uses a small isosceles-triangle length problem, a compact feature backend, and explicitly specified geometric elements. The output is a JSON object containing candidate scores, the selected premises, the numeric answer, and proof legality. It is a functional example rather than a benchmark measurement.

## 📚 Data

The manuscript uses Geometry3K and the official problem-type split of PGPS9K. Keep the official test problems outside training, validation, and checkpoint selection.

| Dataset | Training | Validation | Test | Protocol |
|:--|--:|--:|--:|:--|
| Geometry3K | 2,101 | 300 | 601 | Official split |
| PGPS9K | 8,022 | Subset of training | 1,000 | Official problem-type split |

The PGPS9K training count refers to the complete official training partition before an optional internal validation split. The alternative 8,433/589 split is not the manuscript's evaluation protocol. The dataset artifacts, original parser predictions, and trained model weights are not included. Convert dataset annotations and independently obtained parser outputs into JSON Lines manifests. The code does not assume an undocumented dataset-specific directory layout.

### Input contract

Each JSONL line contains one problem. Coordinates and mark boxes are expressed in original image pixels. Segment IDs are endpoint pairs separated by colons; angle IDs use `endpoint:vertex:endpoint`. The loader canonicalizes segment direction and angle endpoints, filters low-confidence proposals, and pads images isotropically to 512 × 512. Rotation transforms both point coordinates and mark boxes. Brightness variation and fine-line image noise do not modify geometric labels.

```json
{
  "id": "triangle-001",
  "group": "diagram-001",
  "image": "images/triangle-001.png",
  "image_size": [512, 512],
  "text": "In triangle ABC, AB = AC and AB = 5. Find AC.",
  "text_entities": ["A:B", "A:C"],
  "points": [
    {"id": "A", "xy": [256, 96], "confidence": 0.99},
    {"id": "B", "xy": [96, 416], "confidence": 0.98},
    {"id": "C", "xy": [416, 416], "confidence": 0.98}
  ],
  "segments": [
    {"points": ["A", "B"], "confidence": 0.98},
    {"points": ["A", "C"], "confidence": 0.98},
    {"points": ["B", "C"], "confidence": 0.97}
  ],
  "angles": [
    {"points": ["A", "B", "C"]},
    {"points": ["A", "C", "B"]}
  ],
  "circles": [],
  "marks": [
    {"id": "tick-1", "kind": "equal_length", "box": [96, 96, 416, 416],
     "operands": ["A:B", "A:C"], "confidence": 0.95}
  ],
  "known": [
    {"kind": "triangle", "args": ["A", "B", "C"]},
    {"kind": "length", "args": ["A:B", "5"]}
  ],
  "goal": {"kind": "find_length", "args": ["A:C"]},
  "options": [3, 4, 5, 6],
  "answer_index": 2,
  "gold_relations": [{"kind": "equal_length", "args": ["A:B", "A:C"]}],
  "gold_premises": [{"kind": "equal_length", "args": ["A:B", "A:C"]}]
}
```

The example's mark box describes a region covering the marked relation. Real data should supply the detected mark region(s) and associated operands when available. Images are relative to the manifest directory. Omit `image` only when using the compact backend, and retain `image_size`. The example is formatted for readability; store one complete JSON object per line in the actual manifest.

- **Parser inputs:** `points`, `segments`, `angles`, `circles`, `marks`, `text_entities`. Confidence defaults to 1.0 if omitted. `text_entities` contains identified entity mentions, not answer labels.
- **Trusted facts:** `triangle`, `on_segment` (strict interior point), `midpoint`, `length`, and `angle_value`. Four-type candidate relations must pass the verification interface and cannot enter through `known`.
- **Goals:** a typed relation to prove, `find_length`, or `find_angle`. A proof goal cannot be used as its own initial premise. Lengths use consistent problem units; numeric angles use degrees.
- **Supervision:** `gold_relations` and `gold_premises` are required for training, and `answer_index` is zero-based. `gold_elements` is optional and uses identifiers such as `point/A`, `segment/A:B`, `angle/A:B:C`, `circle/O`, and `mark/tick-1`. These fields are not used by the inference path.
- **Grouping:** use the same `group` for questions attached to the same source diagram. Problem IDs must be disjoint across partitions. Diagram-group overlap is rejected by default; `--allow-shared-diagrams` permits it only when a documented official split requires shared diagrams.

The current theorem inventory covers equality and direction transitivity, parallel-perpendicular transfer, isosceles base-angle and median theorems, midpoint definitions, right angles, equal-measure transfer, triangle angle sum, Pythagorean relations, and collinear segment addition. The numerical solver accepts finite real-valued options. Circle proposals are retained for parsing diagnostics; circle-specific theorem deductions and symbolic algebra beyond the listed rules require additional implementations.

## 🚀 Training and evaluation

```bash
python run.py --seed 42 --device cuda train \
    --train data/geometry3k/train.jsonl \
    --val data/geometry3k/val.jsonl \
    --output runs/geometry3k/full

python run.py --device cuda evaluate \
    --checkpoint runs/geometry3k/full/best.pt \
    --test data/geometry3k/test.jsonl \
    --predictions runs/geometry3k/predictions.jsonl
```

On Windows PowerShell, replace shell line continuations with backticks or run the commands on one line. Training records validation metrics in `history.jsonl` and writes `best.pt` and `last.pt`. The best checkpoint is chosen using validation answer accuracy. Each experiment requires a fresh output directory. Evaluation loads the stored configuration and ablation setting, checks split isolation, and does not update model parameters.

For CPU workflow checks, pass `--backend compact` and use a short experiment configuration. The compact backend is not the manuscript's ResNet-50/BERT architecture and must not be used to claim its benchmark performance.

### Hyperparameters

The following defaults are taken from Section 4.1 of the manuscript. Override fields through a JSON configuration passed to `train --config PATH`.

| Setting | Value |
|:--|:--|
| Image size / text length | 512 × 512 / 128 |
| Batch size / epochs / dropout | 16 / 100 / 0.20 |
| AdamW learning rate / minimum | 1 × 10⁻⁴ / 1 × 10⁻⁶ |
| Warm-up / weight decay | 5 epochs / 0.01 |
| Rotation / brightness / fine-line noise | ±5° / 0.15 / 0.20 |
| Maximum points / lines / circles / angles | 50 / 40 / 10 / 80 |
| Element / mark confidence | 0.50 / 0.50 |
| Geometric temperature | 0.05 |
| Measurement / mark / text weights | 1.00 / 0.30 / 0.20 |
| Relation confidence / deviation gates | 0.60 / 0.08 |
| Semantic attribution temperature | 0.07 |
| Relevance / conflict / cardinality penalties | 0.50 / 0.40 / 0.10 |
| Maximum key premises | 12 |
| Selection-loss conflict weight | 0.40 |
| Premise / answer / legality loss weights | 1.00 / 1.00 / 0.50 |
| Maximum proof steps / path penalty | 20 / 0.05 |

Additional implementation settings (`embedding_dim=128`, `exact_limit=16`, `proof_beam=4`, `max_facts=4000`, `rule_limit=4000`, `proof_expansion_limit=6000`, and theorem matching weights of 0.5 each) are configurable and are not values reported in the manuscript. Explicit L2 regularization defaults to zero; AdamW applies the specified weight decay. Set `l2_weight` when an independently established Eq. (10) coefficient is available. The confidence weights and relation-specific biases are trainable, with the latter initialized to zero.

### Ablations

| Manuscript setting | CLI option |
|:--|:--|
| GRKPS | `--ablation full` |
| Baseline | `--ablation baseline` |
| w/o GRV | `--ablation no_grv` |
| w/o SA | `--ablation no_sa` |
| w/o CP | `--ablation no_cp` |
| w/o KPS | `--ablation no_kps` |

Baseline bypasses verification and subset selection; `no_grv` bypasses both gates; `no_sa` removes the text-evidence term; `no_cp` removes conflict penalties from selection and premise supervision; `no_kps` passes verified premises to the solver without cardinality-constrained optimization. Each setting retains the proof-goal exclusion and bounded search. These are operational definitions for the present codebase.

### Evaluation metrics

The evaluator reports percentages and raw numerators/denominators. Definitions with unspecified denominator conventions in the manuscript are made explicit below.

| Metric | Computation |
|:--|:--|
| GEPA | Micro intersection-over-union of canonical element ID sets, when annotated |
| GRRA | Binary correctness of four-type candidate decisions, including missed annotated relations |
| FA | Fraction of problems with exact equality between selected and annotated four-type relation sets |
| CCR | Selected relations involved in at least one detected incompatible pair / selected relations |
| AA | Correct numeric completion answers / all answer-labeled problems; unsolved problems count as wrong |
| RSLR | Valid emitted proof steps / all emitted proof steps |
| SolveRate | Problems with an answer or derived proof / all problems |

An undefined denominator is reported as `null`. RSLR measures emitted proofs, which are filtered by sequential replay. Thus it does not quantify rejected search branches, and it should not be directly equated with the manuscript's reported legality rates without matching its original evaluation procedure. The restricted conflict library detects parallel/perpendicular contradictions on the same segment pair; broader contradictions require additional sound rules.

## 🧪 Validation and scope

Three successive code-review and regression-testing rounds were executed on CPU using Python 3.13 and PyTorch 2.10.0. They used small, controlled geometry problems rather than the benchmark datasets.

| Round | Executed checks | Result and revision |
|:--|:--|:--|
| 1 | 10 | All passed; checked deviations, dual gates, exact subset scores, proof replay, and gradients. |
| 2 | 14 | All passed; excluded the proof goal from initial premises, added configuration and mark filtering checks, and tested rotation and numerical deductions. |
| 3 | 18 | All passed after revision; exercised all six configurations, randomized exhaustive subset comparisons, checkpoint round-trip, split isolation, and midpoint deductions. Added bounded proof expansion after the unrestricted baseline search exceeded the test time budget. |

The regression suite includes malformed-proof rejection, empty candidate pools, and a one-epoch training/validation/checkpoint/test cycle. Run `python -m unittest -v test_grkps` to repeat these checks. The demonstrations and tests use the compact feature backend. They establish functional behavior of the included code and do not constitute k-fold benchmark cross-validation.

**Implementation scope.** This codebase implements the relation-verification, premise-selection, and symbolic-reasoning stages of the described method. The paper does not specify a complete raw-image point/line/circle/angle detector, text entity extractor, original theorem database, or dataset conversion logic. Consequently, the multimodal feature module operates on supplied element proposals and textual mentions. It does not independently detect all primitives from an unannotated image. The original complete pipeline requires those external components and the original supervision. The discrete candidate gate, subset optimization, and theorem search are not differentiated; answer gradients flow through scores of discovered candidate proof paths, and hard legality flags are diagnostic constants. If no answer path is discovered, the answer term supplies no useful gradient. These choices must be reviewed before claiming equivalence to the original training procedure.

The pretrained BERT/ResNet-50 pipeline, CUDA execution, official datasets, full-length training, reported paper metrics, and computational-complexity numbers have not been reproduced in these checks. No model checkpoints or benchmark results are shipped. Actual reproduction requires verified parser outputs, compatible pretrained weights, the full theorem inventory, and matching evaluation definitions.

## 📝 Citation

```bibtex
@misc{hou_grkps,
  title  = {Visual-Symbolic Geometry Reasoning with Relation Verification
            and Conflict-Aware Premise Selection},
  author = {Hou, Zhihui and Peng, Yaxu and Zhang, Xiaofei},
  note   = {Manuscript}
}
```

Update the bibliographic metadata with the final publication venue, year, and DOI when available.
