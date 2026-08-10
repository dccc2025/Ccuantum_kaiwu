# CCuantuMM Kaiwu

## Overview

This repository is a compact FAUST shape-matching migration of
[CCuantuMM (CVPR 2023)](https://github.com/HarshilBhatia/CCuantuMM). It keeps
the original cycle-move QUBO construction while replacing the original solver
integration with Kaiwu 1.3.1 local classical simulated annealing (SA). No QPU,
cloud quantum service, or remote optimization backend is used.

The primary release workflow fixes one FAUST shape as an anchor and matches
each remaining shape independently to that anchor. For ten selected shapes,
this produces nine source-to-anchor permutations. The repository also retains
the original triplet pipeline for three-shape cycle-consistent experiments.

## Core workflow

For every non-anchor shape, the batch runner performs the following operations:

1. Load the precomputed geodesic matrix, HKS descriptors, and labels from the
   FAUSTLR MATLAB file.
2. Build an initial source-to-anchor permutation with HKS descriptor similarity
   and the Hungarian assignment algorithm.
3. Score every source vertex by its accumulated pairwise geodesic distortion.
4. Select the highest-distortion vertices and generate a round-robin schedule of
   candidate pair cycles.
5. Construct a binary QUBO whose variables decide which cycles are applied.
6. Convert the QUBO matrix to an Ising matrix and solve it with Kaiwu local SA.
7. Decode the returned spins, update the permutation, and repeat for the
   configured number of steps.
8. Report correspondence energy, normalized geodesic errors, and PCK.

The batch objective is a fixed-anchor, star-shaped matching objective. Targets
are optimized independently, so this workflow does **not** impose global cycle
consistency among all nine targets. The triplet implementation in `main.py`
uses the three-shape QUBO when that form of joint consistency is required.

## Repository layout

```text
.
|-- ccuantum_kaiwu/
|   |-- config.py       # FAUST experiment validation
|   |-- data.py         # MATLAB data loading
|   |-- matching.py     # cycle schedules and permutation updates
|   |-- metrics.py      # distortion energy and PCK
|   |-- pipeline.py     # original three-shape pipeline
|   |-- qubo.py         # two-shape and three-shape QUBO construction
|   `-- solver.py       # Kaiwu local-SA adapter
|-- scripts/
|   |-- match_anchor_batch.py
|   `-- run_anchor_batch.sh
|-- main.py             # three-shape command-line entry point
`-- requirements.txt
```

Generated results, datasets, `docs/`, and `tmp_visible/` are intentionally
excluded from Git.

## Dataset

Use the authors' preprocessed FAUSTLR data from:

- [HarshilBhatia/CCuantuMM - FAUSTLR](https://github.com/HarshilBhatia/CCuantuMM/tree/main/FAUSTLR)

This repository does not redistribute the dataset. The supported subset
contains 11 registered and downsampled shapes with IDs `0` through `10`:

```text
FAUSTLR/
|-- tr_reg_lr_000.mat
|-- tr_reg_lr_001.mat
|-- ...
`-- tr_reg_lr_010.mat
```

Each file must contain `geodesics`, `hks`, and `labels` arrays with a common
vertex count. The verified files contain 502 vertices per shape. Place the
directory anywhere and pass its path through `DATA_DIR` or `--data-dir`.

## Environment

The verified server environment is:

```text
Python 3.10.20
Kaiwu 1.3.1
/Node10_nvme/iat2/miniconda3/envs/quantum_env/bin/python
```

Dependencies are pinned in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Run the ten-shape experiment

On the configured server:

```bash
ssh tsinghua
cd /essfs10/daicheng/CCuantum_kaiwu
bash scripts/run_anchor_batch.sh
```

The shell script runs shapes `0,1,2,3,4,5,6,7,8,9`, fixes shape `0` as the
anchor, and writes:

```text
results/faust_anchor_0_shapes_0_9_sa/result.json
```

Its defaults can be overridden without editing the script:

```bash
ANCHOR_ID=3 \
SHAPE_IDS=0,1,2,3,4,5,6,7,8,9 \
STEPS=3 READS=32 SWEEPS=50 SEED=1 \
bash scripts/run_anchor_batch.sh
```

The anchor ID must be included in `SHAPE_IDS`. To use another environment or
dataset location, set `PYTHON_BIN`, `DATA_DIR`, or `OUTPUT_DIR`.

The equivalent direct Python command is:

```bash
/Node10_nvme/iat2/miniconda3/envs/quantum_env/bin/python \
  scripts/match_anchor_batch.py \
  --data-dir /essfs10/daicheng/datasets/FAUSTLR \
  --output-dir results/faust_anchor_0_shapes_0_9_sa \
  --shape-ids 0,1,2,3,4,5,6,7,8,9 \
  --anchor-id 0 \
  --nr-worst 4 \
  --steps 1 \
  --reads 8 \
  --sweeps 5 \
  --seed 0
```

## Output

`result.json` records:

- the fixed anchor and target shape IDs;
- the `Kaiwu local classical SA` backend identifier;
- all solver parameters and the number of returned candidates;
- one 502-entry source-to-anchor permutation per target;
- initial and final correspondence energies;
- per-target PCK@0.1 and the aggregate PCK curve.

For registered FAUSTLR meshes, evaluation assumes that source vertex `i`
corresponds to anchor vertex `i`. Therefore the normalized error for a predicted
mapping `p(i)` is `D_anchor[p(i), i] / max(D_anchor)`. The loader validates and
retains `labels`, but this implementation's PCK calculation uses the registered
same-index ground truth rather than the label array.

## Verified experiment

The following run was completed with shape `0` as anchor and parameters
`nr_worst=4`, `steps=1`, `reads=8`, `sweeps=5`, and `seed=0`.

| Target | Initial energy | Final energy | Change | PCK@0.1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 22761.595546 | 22761.252303 | -0.343243 | 87.85% |
| 2 | 21837.920525 | 20844.246582 | -993.673943 | 89.64% |
| 3 | 33908.699825 | 31944.217939 | -1964.481886 | 86.85% |
| 4 | 20055.977829 | 19206.323531 | -849.654298 | 92.43% |
| 5 | 2614.155713 | 2497.023269 | -117.132444 | 100.00% |
| 6 | 34372.169617 | 33462.024954 | -910.144663 | 86.25% |
| 7 | 52605.939027 | 51739.989942 | -865.949086 | 73.51% |
| 8 | 13734.032847 | 12900.846798 | -833.186049 | 95.02% |
| 9 | 46897.008159 | 46893.495840 | -3.512319 | 79.48% |

Aggregate PCK@0.1 was **87.8929%**. All nine final correspondence energies were
lower than their HKS-initialized values. The workflow solved 27 small QUBOs and
evaluated 123 candidates returned by Kaiwu SA.

These settings are intended as a reproducible integration run, not a converged
paper benchmark. Increase `steps`, `reads`, and `sweeps`, and report multiple
random seeds for a formal comparison.

## Original three-shape entry point

The retained triplet pipeline automatically chooses the lowest-initial-energy
anchor among exactly three shapes:

```bash
/Node10_nvme/iat2/miniconda3/envs/quantum_env/bin/python main.py \
  --data-dir /essfs10/daicheng/datasets/FAUSTLR \
  --output-dir results/faust_0_1_2 \
  --shape-ids 0,1,2 \
  --nr-worst 4 --steps 1 --reads 8 --sweeps 5 --seed 0
```

## Attribution and license notice

The matching formulation and FAUSTLR preprocessing originate from the upstream
CCuantuMM project and paper:

> H. Bhatia et al., "CCuantuMM: Cycle-Consistent Quantum-Hybrid Matching of
> Multiple Shapes," CVPR 2023.

```bibtex
@inproceedings{bhatia2023ccuantumm,
  title     = {CCuantuMM: Cycle-Consistent Quantum-Hybrid Matching of Multiple Shapes},
  author    = {Bhatia, Harshil and Tretschk, Edith and L{\"a}hner, Zorah and
               Benkner, Marcel Seelbach and M{\"o}ller, Michael and Theobalt,
               Christian and Golyanik, Vladislav},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2023}
}
```

This migration does not grant additional rights to the upstream code or data.
The upstream repository states non-commercial and redistribution restrictions;
review and follow its license terms before using or redistributing this work.
