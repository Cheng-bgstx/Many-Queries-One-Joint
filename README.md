# Many Queries, One Joint Distribution: Consistent Attribute Completion for Text-to-Image Generation

Official code repository for **Many Queries, One Joint Distribution: Consistent Attribute Completion for Text-to-Image Generation**  
*Youcheng Fan, Haozhe Jia, Wenshuo Chen (Shandong University)*

<p align="center">
  <img src="assets/fig1_overview.png" width="96%" alt="Consistency across related prompts"/>
</p>

## Overview

Text-to-image (T2I) pipelines routinely receive partially specified prompts and complete unspecified attributes one prompt at a time, either inside the diffusion model or via an LLM prompt rewriter. Completing each prompt independently can violate a basic **compatibility** condition: outputs for a partial prompt should equal the mixture of outputs for its more specific variants, as whenever one underlying population is sampled.

This repository provides the full implementation of our framework:
1. **Compatibility auditing & KL cost decomposition** (`ExLCI₃`, non-nested universal-inference $e$-tests for $\mathcal{C}=0$ and $\mathcal{C}_B=0$, and within-set permutation tests for $I(R;X\mid B)=0$).
2. **Tractable shared-joint fitting from black-box LLM completions** via product-Bernoulli mixtures under **Conditional MLE** ($F$) and **Pooled MLE** ($H$), with exact $O(CK)$ conditioning and sampling.
3. **Compatible Minimax Center** ($q^\dagger$) minimizing $\max\{R_F(q), R_H(q)\}$ over strictly positive shared joints, with both an exact Walsh-accelerated matrix-balancing solver ($K \le 16$) and an enumeration-free sampled solver + rejection sampler evaluated on single-attribute tasks up to $K = 128$ attributes.
4. **End-to-end T2I & downstream evaluation** across four visual attribute domains (**CelebA**, **CUB-200-2011**, **SUN Attribute**, **AwA2**), open and API LLMs, two generators (**SDXL-Turbo**, **FLUX.1-schnell**), two visual attribute classifiers (**CLIP ViT-L/14 probes**, **Qwen2.5-VL-7B**), and downstream synthetic-data classification.

<p align="center">
  <img src="assets/fig2_method.png" width="96%" alt="Fitting and conditioning one shared joint"/>
</p>

---

## Repository Structure

The CelebA selection analysis (`code/v2/selection_effect.py`) computes attribute frequencies locally from the training labels, validation requests and five validation completion pools (ten completions per request). Run it after generating these inputs. The frequency table is excluded from this release.

> **Note on data exclusion:** In accordance with dataset licenses and repository hygiene, **no raw datasets, images, model checkpoints, or cached raw LLM/image outputs are included in this repository.** Only source code and lightweight prompt-protocol manifests (`code/protocol/`) are tracked. See [External Datasets & Checkpoints](#external-datasets--checkpoints) below for full preparation instructions.

```text
Many-Queries-One-Joint/
├── assets/                 # Paper overview figures (synthetic illustrations only)
├── code/
│   ├── protocol/           # Lightweight JSON prompt manifests & selected attribute lists
│   │   ├── celeba/         # K=16 faces (56 held-out cases)
│   │   ├── cub/            # K=14 birds (45 held-out cases)
│   │   ├── sun/            # K=12 scenes (48 held-out cases)
│   │   └── awa2/           # K=14 animals (52 held-out cases)
│   ├── v2/                 # Core joint models, LLM completion, T2I rendering & auditing
│   │   ├── layout.py       # Portable workspace root via MQJ_ROOT
│   │   ├── core.py         # Product-Bernoulli mixture, ExLCI₃, nested cases
│   │   ├── joints.py       # Conditional/Pooled MLE fitting, EM, any-order network
│   │   ├── demo.py         # Standalone CPU quickstart & exact identity check
│   │   ├── prepare_celeba.py / cub_prepare.py / sun_prepare.py / awa2_prepare.py
│   │   ├── llm_plan.py / api_plan.py / freetext_plan.py
│   │   ├── distill.py / save_baseline_joints.py / same_info_baselines.py
│   │   ├── render.py / second_reader_renderer.py / vlm_oracle.py
│   │   └── audit_images.py / internal_audit.py / vision_downstream_and_quality.py
│   ├── t2i/                # CLIP ViT-L/14 probe training & T2I evaluation helpers
│   └── paper_scripts/      # Paper asset helper scripts
├── analysis/               # Statistical analysis, minimax center & scalability solvers
│   ├── scalable.py         # Exact & sampled minimax-center solver + rejection sampler
│   ├── center_bounds.py    # Simultaneous 95% tilted concentration fitting-gap bounds
│   ├── wide_center.py      # High-dimensional (K=40, 64, 128) single-attribute study
│   ├── compromise.py       # Per-fit & global prior mixture vs. minimax center
│   ├── decompose.py        # Coupling-based conditional-minus-pooled NLL decomposition
│   ├── fresh.py            # Non-nested universal-inference & permutation tests
│   ├── paired.py           # Cluster-bootstrap paired image comparisons
│   ├── crossrender.py      # Matched 4-dataset SDXL-Turbo evaluation
│   ├── center_score.py     # Minimax center vs. baselines on rendered images
│   ├── ising.py / trees.py / backoff.py / interactions.py / macrocompare.py
│   └── theory_checks.py    # Exact numerical checks of theoretical identities
├── requirements.txt        # Pinned Python dependencies
├── LICENSE                 # MIT License
└── README.md
```

---

## Installation

Python 3.10+ and PyTorch (with CUDA for LLM inference and image generation; CPU is sufficient for the quickstart demo and mathematical/solver routines) are required:

```bash
git clone https://github.com/Cheng-bgstx/Many-Queries-One-Joint.git
cd Many-Queries-One-Joint
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `MQJ_ROOT` to a local working directory where downloaded datasets, model caches, and intermediate run outputs will be stored (defaults to `code/work/` if unset):

```bash
export MQJ_ROOT=/path/to/your/workspace
```

---

## Quickstart (No Dataset or GPU Required)

Verify the core conditioning identity and compatibility audit immediately on CPU (~1 second):

```bash
python code/v2/demo.py
```

This runs conditional MLE fitting on a synthetic incompatible prompt rewriter ($K=4$), verifies exact agreement between closed-form conditioning and full $2^K$ state enumeration (`joint_projected_tv ≈ 0` up to machine precision), and confirms `ExLCI₃` drops from `~1.0` to `~0.0`.

---

## External Datasets & Checkpoints

All four benchmark datasets and pretrained models are publicly available from their official sources and must be obtained directly by the user under their respective licenses. Place raw downloads under `$MQJ_ROOT/raw/` (or `$MQJ_ROOT/data/celeba_dl/celeba/` for CelebA):

### 1. Datasets

| Domain | Attributes ($K$) | Official Source | Expected Raw Location under `$MQJ_ROOT` | Preparation Script |
| :--- | :---: | :--- | :--- | :--- |
| **CelebA** | 16 (and 40 for scaling) | [Liu et al., ICCV 2015](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) | `data/celeba_dl/celeba/` (`img_align_celeba.zip`, `list_attr_celeba.txt`, `list_eval_partition.txt`) | `python code/v2/prepare_celeba.py` & `python code/v2/build_attrs40.py` |
| **CUB-200-2011** | 14 (and 128 for scaling) | [Wah et al., Caltech 2011](https://www.vision.caltech.edu/datasets/cub_200_2011/) | `raw/cub/CUB_200_2011/` | `python code/v2/cub_prepare.py` |
| **SUN Attribute** | 12 (and 64 for scaling) | [Patterson & Hays, CVPR 2012](https://cs.brown.edu/~gmpatter/sunattributes.html) | `raw/sun/` (`SUNAttributeDB/` + images) | `python code/v2/sun_prepare.py` |
| **AwA2** | 14 | [Xian et al., TPAMI 2019](https://cvml.ista.ac.at/AwA2/) | `raw/awa2/` (`Animals_with_Attributes2/`) | `python code/v2/awa2_prepare.py` |

Each preparation script generates processed numpy arrays (`images224.npy`, `labels.npy`, `split.npy`, or `attrs40.npy`/`splits.npz` for CelebA) locally inside `$MQJ_ROOT/data/<domain>/`. You can verify label integrity against the protocol manifests with:

```bash
V2_DOMAIN=cub python code/v2/check_labels.py
```

### 2. Pretrained Models

The experiments use the following publicly released Hugging Face checkpoints (plus optional OpenAI / Anthropic API access for proprietary LLM checks on CelebA):

- **Open LLMs (prompt completion):**
  - `Qwen/Qwen2.5-3B-Instruct`
  - `meta-llama/Llama-3.1-8B-Instruct`
  - `Qwen/Qwen3-8B` (and `Qwen/Qwen3-14B` on CelebA)
- **Image Generators:**
  - `stabilityai/sdxl-turbo` (primary generator, 2 steps at 512×512)
  - `black-forest-labs/FLUX.1-schnell` (cross-generator check on CelebA)
- **Visual Attribute Classifiers:**
  - `openai/clip-vit-large-patch14` (frozen backbone with L2 linear probes trained via `code/v2/clip_probe40.py` / `code/v2/probe_natural.py` / `code/v2/cub_probe.py`)
  - `Qwen/Qwen2.5-VL-7B-Instruct` (cross-classifier check on CelebA)

For proprietary API evaluation (`code/v2/api_plan.py`), provide your own OpenAI-compatible endpoint URL and API key via local configuration; no keys or endpoints are stored in this repository.

---

## Reproducing the Pipeline

Set `V2_DOMAIN` to `celeba`, `cub`, `sun`, or `awa2` before running domain-specific scripts:

```bash
export MQJ_ROOT=/path/to/your/workspace
export V2_DOMAIN=celeba
```

### Step 1: Train Visual Attribute Classifiers & Reference Models
```bash
# Train frozen CLIP ViT-L/14 probes (use probe_natural.py / cub_probe.py for cub, sun, awa2)
python code/v2/clip_probe40.py

# Fit dataset-trained reference models (EM mixture & any-order network)
python code/v2/fit_data_models.py
```

### Step 2: Sample LLM Completions & Fit Shared Joints
```bash
# Sample black-box LLM attribute completions on fitting & held-out prompts
python code/v2/llm_plan.py

# Fit Conditional MLE (F) and Pooled MLE (H) product-Bernoulli mixtures
python code/v2/distill.py
python code/v2/save_baseline_joints.py

# Evaluate paired model families (Ising, 3rd-order log-linear, smoothed table, mixture, Chow-Liu)
python analysis/ising.py --extract "$MQJ_ROOT" --protocol code/protocol
python analysis/interactions.py --extract "$MQJ_ROOT" --protocol code/protocol
python analysis/trees.py --extract "$MQJ_ROOT" --protocol code/protocol
```

### Step 3: Solve the Compatible Minimax Center & Scalability Checks
```bash
# Exact minimax center (K <= 16) vs. equal / global / per-fit prior mixtures
python analysis/compromise.py --extract "$MQJ_ROOT" --protocol code/protocol

# Sampled solver & simultaneous 95% tilted concentration bounds (K = 40, 64, 128)
python analysis/wide_center.py --extract "$MQJ_ROOT" --protocol code/protocol
python analysis/center_bounds.py
```

### Step 4: Render Images, Audit Consistency & Run Downstream Evaluation
```bash
# Render paired streams (independent diffusion seeds per batch C, U, V; shared across methods)
python code/v2/render.py
python code/v2/audit_images.py

# Cross-dataset matched evaluation & minimax center image audit
python analysis/crossrender.py --n 250 --extract "$MQJ_ROOT" --protocol code/protocol
python analysis/center_score.py --extract "$MQJ_ROOT" --protocol code/protocol

# Non-nested universal-inference & permutation tests + NLL coupling decomposition
python analysis/fresh.py --protocol code/protocol
python analysis/decompose.py --extract "$MQJ_ROOT" --protocol code/protocol

# Downstream CLIP linear-probe classification study on CelebA
python code/v2/vision_downstream_and_quality.py eval
```

---

## Key Empirical Findings (Summary)

- **Cross-prompt inconsistency is pervasive:** Non-nested universal-inference tests reject compatibility ($\mathcal{C}=0$ and $\mathcal{C}_B=0$) in **8/8** tested dataset–LLM combinations ($p < 5 \times 10^{-85}$, 24-test Bonferroni).
- **Shared-joint conditioning enforces consistency by construction:** Conditioning one tractable product-Bernoulli mixture reduces mean dataset-frequency image discrepancy (`ExLCI₃(t) × 100`, 250/batch across 4 datasets × 3 open LLMs) from **9.5** (LLM completion) to **5.4** under Conditional MLE (improving **12/12** combinations; **11/12** Bonferroni-12 CIs exclude zero) and **3.5** under Pooled MLE.
- **Objective choice shifts unspecified attributes more than architecture:** Across four paired model families (Pairwise Ising, 3rd-order log-linear, smoothed $2^K$ table, Bernoulli mixture), switching from Pooled to Conditional MLE shifts held-out LLM triple TV by **−10.6 to −10.7** points and dataset triple TV by **+10.1 to +10.2** points, compared with **≤ 0.4** points across model families per objective.
- **Compatible Minimax Center bridges both objectives:** On held-out prompts (60 fits), the minimax center lowers the larger mean KL divergence to $F, H$ from **0.227** (per-fit optimized prior mixture) to **0.157 nats** (60/60 wins), sits between Conditional and Pooled MLE on images (`ExLCI₃(t) × 100 = 4.4`), and scales via our sampled solver to single-attribute tasks with up to **128 attributes** (simultaneous 95% fitting-gap bounds `< 0.0011 nats`, median fit time `1.35 s`).

---

## Citation

If you find this code or framework useful in your research, please cite:

```bibtex
@inproceedings{fan2027manyqueries,
  title     = {Many Queries, One Joint Distribution: Consistent Attribute Completion for Text-to-Image Generation},
  author    = {Fan, Youcheng and Jia, Haozhe and Chen, Wenshuo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

This project is released under the [MIT License](LICENSE). Third-party datasets (CelebA, CUB-200-2011, SUN Attribute, AwA2) and pretrained models remain subject to their respective licenses.
