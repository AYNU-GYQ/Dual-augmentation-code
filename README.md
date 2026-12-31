# OBWX — Dual-Augmented Supervised Contrastive Learning for Few-Shot Confusable Palaeocharacter Recognition

Training and evaluation code for the OBWX benchmark of ancient Chinese character recognition. The accompanying paper addresses **few-shot recognition under train–evaluation label-space mismatch**: the training set covers 6,650 classes, but only 3,447 are evaluable, leaving 3,203 *void* (train-only) classes. The proposed method replaces within-batch same-class co-occurrence with two independent augmentations of one image as the positive pair, and repurposes void-class images as a negative pool.

> **Paper:** *Mitigating Train-Test Category Mismatch for Few-Shot Confusable Palaeocharacter Recognition via Dual-Augmented Contrastive Learning.*
> **Dataset:** OBWX v1.0 — Zenodo, CC BY 4.0, DOI `10.5281/zenodo.20037584`.
> **License:** MIT (see [LICENSE](LICENSE)).

---

## 1. What this repository contains

| Path | Purpose |
|---|---|
| `config.yaml` | Global configuration (data roots, training, optimizer, augmentation, split, model defaults, seed). |
| `requirements.txt` | Python dependencies. |
| `data/preprocess.py` | Raw → processed conversion and train/val/test split. |
| `data/ancient_augment.py` | Morphology-preserving augmentation (flips disabled). |
| `data/published_augment.py` | Augmentation presets of published baselines (Table 7). |
| `data/void_coverage_ablation.py` | Builds coverage-ablated data roots. |
| `training/run_v2.py` | **Main entry point** for the scheme-based experiments (A–G2). |
| `training/run_table7.py` | Published-method baselines (EASY / Orc-Bert / FFD). |
| `training/{losses,train_supcon,void_class}.py` | SupCon loss, training loop, void-class machinery. |
| `models/` | Backbones: `maxvit_t`, `fusion`, and baselines. |
| `scripts/gpu_pipeline.sh` | One-command GPU pipeline (`probe`/`verify`/`train`/`reval`/`attrib`/`status`/`all`). |
| `scripts/reval_eval_head.py` | Independent re-evaluation for 3,447-class heads (scheme 3/4). |
| `scripts/reval_closed_set.py` | Independent re-evaluation for 6,650-class heads (scheme 0/1/2). |
| `scripts/attribute_chain.py` | Additive decomposition of the total gain (Table 3). |
| `scripts/paired_mcnemar.py` | Paired McNemar tests with Holm–Bonferroni correction (Table 8). |
| `scripts/measure_cost.py` | Training / inference cost measurement (Appendix tables). |
| `scripts/void_similarity_probe_v2.py` | Zero-training probes of the void-class premise. |
| `scripts/make_fig8.py` | t-SNE + confusion-pair visualisation (Figure 8). |
| `scripts/run_coverage_ablation.sh` | End-to-end coverage-ablation pipeline. |
| `sync_to_gpu.sh`, `void_class_files.md5` | Sync the experiment code to the GPU host with md5 verification. |
| `docs/项目实验总清单_命令与说明_2026-11-10.md` | **Authoritative** command inventory and result ledger. |
| `docs/完整实验步骤_2026-12-03.md` | Step-by-step reproduction guide (this release). |

`training/benchmark.py` is an earlier multi-model benchmark utility and is **not** the entry point for the paper's experiments; use `training/run_v2.py`.

---

## 2. Installation

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+, PyTorch 2.0+, CUDA-capable GPU. A single RTX 4090 (24 GB) suffices for the main table at batch size 64 / 32; the dual-view scheme (3) halves the configured batch size automatically (`run_v2.py`).

---

## 3. Data

Place the raw per-class image directories in `data/obwx_raw/` (one directory per class, named by class id), then:

```bash
python data/preprocess.py
```

This writes `data/obwx_processed/{train,val,test}/<class>/*.jpg` plus `class_mapping.json`, `preprocess_stats.json`, and `failed_files.txt`. Configuration is read from `config.yaml` (`data.raw_root`, `data.processed_root`); the script has no CLI flags and fixes `random.seed(42)` / `np.random.seed(42)` internally.

**Two sample-count regimes must not be confused:**

| Regime | Train images | Per-class statistics | Role |
|---|---:|---|---|
| Original | 74,047 | mean 11.13, median 4, min 1; 81.4% of classes < 15 | Defines void classes (original count ≤ 3) |
| Augmented | 118,359 | every class ≥ 15, mean 17.80; void images 48,045 (40.6%) | Actual training input |

Processed split: 6,650 train classes, 3,447 val classes, 3,447 test classes; 9,540 val and 12,582 test images. `vc_head_dim` is 6,650 for the open-set protocol and 3,447 for the closed-set protocol.

> **Important.** Only `data/obwx_processed/` is valid; the identically named directory at the repository root is corrupted. See §7 for the split-determinism caveat.

---

## 4. Quick start — reproduce Table 3 in one command

```bash
bash scripts/gpu_pipeline.sh all
```

This runs `probe → verify → train → reval → attrib → status` in the required order. The zero-training stages (`probe`, `verify`) must run **before** training because they fix the reporting conventions. Environment variables:

```bash
EPOCHS=80 PY=python MODEL=maxvit_t TAG_SUFFIX= CUDA_VISIBLE_DEVICES=0 \
  bash scripts/gpu_pipeline.sh all
```

Stage overview:

| Stage | Command | Cost |
|---|---|---|
| 0 | `bash scripts/gpu_pipeline.sh probe` | minutes |
| 1 | `bash scripts/gpu_pipeline.sh verify` | minutes |
| 2 | `bash scripts/gpu_pipeline.sh train` | hours |
| 2b | `bash scripts/gpu_pipeline.sh reval` | minutes |
| 3 | `bash scripts/gpu_pipeline.sh attrib` | seconds |
| — | `bash scripts/gpu_pipeline.sh status` | seconds |

---

## 5. Experiment matrix — scheme / switches / re-evaluation

Every row is defined by `scheme` plus switches. The re-evaluation entry **must** match the row's label space.

| Row | Training command (`python -m training.run_v2 …`) | Label space | Re-evaluation entry | reval `--scheme` |
|---|---|---|---|---|
| A open-set CE | `--scheme 0 --model maxvit_t --tag s0_base` | full (6,650) | `reval_closed_set.py --tta 0` | n/a |
| B inference mask | *not trained* — read A's closed-set value | full (6,650) | `reval_closed_set.py --tta 0` | n/a |
| C / C′ class-weight CE | `--scheme 2 --void-weight {0.3,0.1} --tag s2_w03/s2_w01` | full (6,650) | `reval_closed_set.py --tta 0` | n/a |
| D prune baseline | `--scheme 4 --tag s4_prune` | eval-only (3,447) | `reval_eval_head.py` | **4** |
| E original SupCon | `--scheme 3 --supcon-weight 0.5 --supcon-pos label --tag s3_e_inbatch` | reordered (3,447) | `reval_eval_head.py` | 3 |
| F no-void negatives | `--scheme 3 --supcon-weight 0.5 --supcon-void-neg 0 --tag s3_f_novoid` | eval-only (3,447) | `reval_eval_head.py` | **4 (not 3)** |
| G1 proposed μ=0.5 | `--scheme 3 --supcon-weight 0.5 --tag s3_sc05` | reordered (3,447) | `reval_eval_head.py` | 3 |
| G2 proposed μ=0.1 | `--scheme 3 --supcon-weight 0.1 --tag s3_sc01` | reordered (3,447) | `reval_eval_head.py` | 3 |

All commands append `--epochs 80 --seed 42`. The dual-backbone comparison (Table 2) repeats with `--model fusion`.

**Two hard-won rules:**

1. **Row F re-evaluates with `--scheme 4`.** In `run_v2.py`, `scheme==3` with `supcon_void_neg==0` produces an `eval_only` label space; `reval_eval_head.py` with `--scheme 3` assumes `reordered` and silently scrambles the indices. The `gpu_pipeline.sh reval` stage passes 3 for F — use the explicit command below instead.
2. **Legacy-head key remapping in `reval_eval_head.py` runs only for `--scheme 3`.** Forcing it on scheme 4 silently destroys the classifier head (this caused an early 0.03% artefact).

Explicit re-evaluation template:

```bash
# scheme 3 / 4 rows
python scripts/reval_eval_head.py \
  --ckpt $(ls -t output/void_class_results/models/best_maxvit_t_<tag>*.pth | head -1) \
  --model maxvit_t --scheme <3|4> --tag <tag>
# scheme 0 / 1 / 2 rows
python scripts/reval_closed_set.py \
  --ckpt $(ls -t output/void_class_results/models/best_maxvit_t_<tag>*.pth | head -1) \
  --model maxvit_t --tag <tag> --tta 0
```

Checkpoint filenames end with **an extra underscore** (`best_maxvit_t_s0_base_.pth`); always locate them via glob `best_<model>_*<tag>*.pth` with the backbone prefix included.

---

## 6. Further experiments

```bash
# Table 3 additive attribution chain
python scripts/attribute_chain.py --probe-dir output/void_class_results/probe \
  --tag maxvit_t --items A=<closed_set…json> B=<…> D=<…> F=<…> G1=<…>

# Table 8 paired McNemar + Holm–Bonferroni (α=0.05)
python scripts/paired_mcnemar.py

# Appendix cost tables (read-only, ~30–45 min)
python scripts/measure_cost.py --rows "A=scheme0:bs64,D=scheme4:bs64,G=scheme3:bs32" \
  --model maxvit_t --epochs 1 --warmup 2 --amp 1 --tag cost_matched \
  --out output/cost/cost_maxvit_t_matched.json

# Table 7 published-baseline comparison (~12 h)
python -m training.run_table7 --aug-preset ffd     --joint-contrast 0 --model maxvit_t --epochs 80 --tag t7_ffd
python -m training.run_table7 --aug-preset orcbert --joint-contrast 0 --model maxvit_t --epochs 80 --tag t7_orcbert
python -m training.run_table7 --aug-preset easy    --joint-contrast 1 --model maxvit_t --epochs 80 --tag t7_easy
# EASY → --scheme 3; FFD/Orc-Bert → --scheme 4

# Figure 8 qualitative visualisation (~10 min)
python scripts/make_fig8.py --ckpt-a <A ckpt> --ckpt-g <G1 ckpt> --model maxvit_t --top-k 25

# Coverage-gradient ablation (c ∈ {0.25,0.5,0.75,1.0})
bash scripts/run_coverage_ablation.sh all

# Multi-seed repeats (42 / 128 / 2026) — see docs/完整实验步骤_2026-12-03.md §6
```

See `docs/项目实验总清单_命令与说明_2026-11-10.md` for the exact per-row commands and expected outputs.

---

## 7. Reported results (single backbone, MaxViT-T, seed 42)

Independent re-evaluation, closed-set protocol (single view, no TTA; test set 12,583 images):

| Row | Accuracy (%) |
|---|---:|
| A open-set CE (closed-set re-eval) | 75.24 |
| D prune baseline | 76.49 |
| E original SupCon | 76.13 |
| F dual-aug, no void negatives | 77.32 |
| G1 proposed μ=0.5 | **77.66** |
| G2 proposed μ=0.1 | 77.49 |

Additive attribution: +0.906 (protocol) + 1.256 (prune) + 0.827 (contrastive) + 0.342 (void pool) = +3.330 pp. Dual augmentation over original SupCon: +1.53 pp, p = 1.82×10⁻⁷ (paired, seed 42). The void pool's marginal contribution (+0.34 pp, p = 0.227) is **not** statistically significant. Multi-seed (42/128/2026): proposed 77.60 ± 0.12%, baseline 75.44 ± 0.30%.

Three evaluation pipelines report different numbers and must not be mixed: (i) training-loop self-report (TTA + prior bias), (ii) `reval_closed_set.py` (augmented/single-view), (iii) `reval_eval_head.py` (single-view, plain argmax). `scheme 3 − scheme 0` conflates method and protocol effects and is **not** a pure method contribution.

---

## 8. Reproducibility notes and known caveats

1. **Local runs are for smoke tests only.** `data/preprocess.py` calls `random.shuffle` after the global random state has been consumed by augmentation padding, so the split depends on traversal order and differs between Windows and Linux (12,582 vs 12,583 test images). This once produced a spurious +16.22 pp local result. **All reported numbers were produced on the GPU host; never validate numbers locally.** A deterministic fix (sort `original_images` before splitting) is identified but deliberately not applied, and is disclosed as a limitation in the paper.
2. **Protocol consistency.** All main results use the 2026-10-24 protocol (80 epochs, seed 42). Do not mix with the older 2026-10-07 protocol (120 epochs).
3. **Isolation discipline.** Do not change the default behaviour of `run_v2.py`, `ancient_augment.py`, `train_supcon.py`, `losses.py`, or the three re-evaluation scripts. Write new artefacts to isolated directories (`output/table7/`, `output/coverage_ablation/`).
4. **Sync discipline.** New or modified experiment files must be added to both `sync_to_gpu.sh`'s `FILES` array and `void_class_files.md5`. Generate the md5 manifest with `md5sum … >` (CRLF); generating it in Python makes every remote check FAIL.
5. **Timing variance.** Cross-session cost measurements vary by up to 37%; compare ratios only within one sub-table.
6. **Seeds.** The reported experiments use seed 42 (main table) and 128 / 2026 (multi-seed repeats), set via `--seed`. `config.yaml` has `random_seed: 42`.
7. **Internal row codes** (A–G2, scheme numbers) are for repository use only; the manuscript uses descriptive method names.

---

## 9. Citation and availability

See the paper's title page for author affiliations, funding, author contributions, and the Code/Data Availability statements. The dataset is archived on Zenodo under CC BY 4.0 (DOI `10.5281/zenodo.20037584`); this repository is released under the MIT License.

> **Note for the submission package.** This README is written for the anonymised repository. The seed list in the Code Availability statement on the title page has been reconciled with §8.6: seed 42 for the main comparison and 128/2026 for the multi-seed repeats. The manuscript lists seven authors; `LICENSE` names nine code copyright holders, which is permissible under the MIT licence but should still be checked against the journal's authorship/copyright policy before the repository is made public.

---

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError` on `python training/run_v2.py` | Use module form: `python -m training.run_v2 …`. |
| Numbers differ on your machine | Local split nondeterminism — see §8.1. Not a code bug in the released pipeline. |
| Table F nonsense accuracy (~random) | Re-evaluated with `--scheme 3`; use `--scheme 4`. |
| Checkpoint not found | Filename has a trailing extra underscore; use the glob in §5. |
| Remote md5 all FAILED | Manifest was written with Python (LF); regenerate with `md5sum … >`. |
| OOM on scheme 3 with batch 64 | Dual views double the effective batch; use batch 32 (`bs32`). |
| `KMP_DUPLICATE_LIB_OK` warning on local CPU | Set the variable; local numbers are smoke-test only regardless. |
