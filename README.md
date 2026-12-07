<div align="center">

# AgentCR

### Self-Improving Agentic Recommendation by Evolving Decision Competence

**Preprint · 2026**

[![Status](https://img.shields.io/badge/Status-Preprint-6366F1?style=for-the-badge)](#overview)
[![Agents](https://img.shields.io/badge/Agents-Memory%20%7C%20Rank%20%7C%20Reflection-0F766E?style=for-the-badge)](#method)
[![Learning](https://img.shields.io/badge/Learning-Experience%20Driven-7C3AED?style=for-the-badge)](#method)
[![Training](https://img.shields.io/badge/Training-Prior--Preserving%20SFT-D97706?style=for-the-badge)](#training)
[![Demo](https://img.shields.io/badge/Data-CD%20Demo-2563EB?style=for-the-badge)](https://drive.google.com/file/d/1gM1_q5YaQtN4RNfy4_rEspn7mm7vnE0n/view?usp=sharing)

<p>
  <b>Know better. Learn to decide better.</b><br/>
  AgentCR transforms recommendation experience into personalized preference knowledge<br/>
  and reusable decision competence by learning <i>what to know</i> and <i>how to decide</i>.
</p>

<p>
  <a href="#overview">📌 Overview</a> &nbsp;·&nbsp;
  <a href="#method">🧭 Method</a> &nbsp;·&nbsp;
  <a href="#datasets">📦 Data</a> &nbsp;·&nbsp;
  <a href="#setup">⚙️ Setup</a> &nbsp;·&nbsp;
  <a href="#running">🚀 Run</a> &nbsp;·&nbsp;
  <a href="#training">🧠 Training</a> &nbsp;·&nbsp;
  <a href="#configuration">🎛️ Configuration</a> &nbsp;·&nbsp;
  <a href="#contact">💬 Contact</a> &nbsp;·&nbsp;
  <a href="#citation">📖 Citation</a>
</p>

</div>

---

<a id="overview"></a>
## 📌 Overview

Large language models are transforming recommender systems into collaborative agentic systems capable of preference understanding, contextual reasoning, and personalized decision-making. However, **knowing more about a user does not necessarily mean knowing how to recommend better.**

Recommendation agents can accumulate personalized knowledge through memory and reflection, yet their ability to translate that knowledge into ranking decisions remains constrained by their decision policies. **AgentCR** treats recommendation experience as a source of both personalized knowledge and reusable decision competence, connecting two complementary learning processes:

| 🧩 Reflective Experience Retention | 🎯 Parametric Experience Internalization |
|---|---|
| **What should the agent know?** | **How should the agent decide?** |
| A Reflection Agent extracts reusable preference guidance from behavioral experience, evolving user-specific memory through structured updates. | A trainable Rank Agent internalizes behavior-grounded ranking supervision, acquiring reusable decision competence across users and contexts. |
| User-specific · Non-parametric | Cross-user · Parametric |
| Evolving preference cognition | Learning decision competence |

```math
\mathcal{A}_{\theta,\mathcal{M}}
\xrightarrow{\;\mathcal{E}\;}
\mathcal{A}_{\theta^{*},\mathcal{M}^{*}}
```

Here, $\mathcal{E}$ denotes accumulated recommendation experiences, $\mathcal{M}$ represents personalized memory, and $\theta$ parameterizes the ranking policy. Reflective retention evolves memory; parametric internalization improves the shared decision policy.

This repository provides the implementation of **AgentCR: Self-Improving Agentic Recommendation by Evolving Decision Competence**, with public-data preparation, collaborative rollout, rank-agent training, and evaluation workflows.

<a id="abstract"></a>
## 📝 Abstract

> Large language models offer new opportunities for agentic recommendation through collaborative reasoning, personalized memory, and contextual decision-making. However, accumulating preference knowledge does not necessarily lead to more effective recommendation decisions. This raises a fundamental question: how can recommendation agents acquire reusable decision competence from behavioral experience? To address this question, we propose AgentCR, a self-improving agentic recommendation framework integrating collaborative experience generation, reflective experience retention, and parametric experience internalization. AgentCR organizes recommendation decisions and observed behavioral outcomes into experiences, retains reusable preference knowledge through reflective memory evolution, and internalizes behavior-grounded supervision through prior-preserving listwise learning. The learned ranking policy is subsequently reintegrated into the collaborative architecture. Extensive experiments across public and industrial datasets demonstrate the effectiveness of AgentCR in both recommendation refinement and preference discrimination. Behavioral analyses further reveal that experience internalization improves decision selectivity, substantially reducing harmful ranking interventions while retaining the ability to correct existing recommendation errors.

---

<a id="features"></a>
## ✨ Design Highlights

- **Experience-driven collaboration.** Memory, Rank, and Reflection Agents connect personalized knowledge, collaborative priors, and observed behavioral outcomes.
- **Structured preference cognition.** User memory organizes long-term preferences, short-term intentions, and reflection-derived ranking guidance.
- **Source-conditioned listwise decisions.** The Rank Agent reasons over candidate semantics, user preferences, and collaborative ordering to generate a complete recommendation ranking.
- **Behavior-grounded experience.** Chronological replay preserves original decision contexts, agent-generated rankings, and observed next-item interactions as reusable experiences.
- **Reflective memory evolution.** Outcome diagnosis becomes reusable preference guidance through structured, deterministic memory updates.
- **Prior-preserving supervision.** The observed positive item is prioritized while the relative ordering of other candidates is retained under incomplete behavioral feedback.
- **Focused competence acquisition.** LoRA fine-tuning updates the Rank Agent while keeping the other agents and the collaborative source fixed during ranker optimization.
- **A shared decision interface.** Training and inference reuse the same prompt builders and require a full candidate permutation as JSON.

<a id="method"></a>
## 🧭 From Recommendation Experience to Decision Competence

```mermaid
flowchart LR
    H[Behavioral history + item metadata] --> M[Memory Agent]
    H --> S[Collaborative source: SASRec]
    S --> C[Candidate slate + source order]
    M --> R[Rank Agent]
    C --> R
    R --> O[Recommendation ranking]
    R --> E[Training experience]
    Y[Observed training outcome] --> E
    E --> F[Reflection Agent]
    F --> U[Structured Memory Updater]
    U --> M
    E --> T[Prior-preserving listwise supervision]
    T --> L[LoRA experience internalization]
    L -->|Updated ranking policy| R
```

The feedback loop uses **training experiences**. Held-out test outcomes are used for evaluation, without updating memory or training the ranker on test labels.

### Three core agent roles · two forms of learning

| Component | Implementation | Role |
|---|---|---|
| Collaborative source | SASRec through RecBole | Retrieve candidates and provide collaborative ordering |
| Memory Agent | Structured LLM memory | Represent historical preferences and current intent |
| Rank Agent | Qwen3-8B; optionally adapted with LoRA | Generate a full listwise ranking conditioned on the available context |
| Reflection Agent | Outcome-conditioned LLM reflection | Extract reusable guidance from training decisions and behavioral feedback |
| Memory Updater | Deterministic structured operations | Consolidate reflection into persistent user and collaborative memory |
| Supporting evidence stage | Evidence Agent in the MAS rollout | Supply candidate-level preference evidence to the MAS ranker |

The release uses **generative listwise ranking**: the output is a JSON permutation of candidate IDs. Source order supplies context; the implementation does not fuse SASRec scores with LLM scores.

### Two supported recommendation settings

| Setting | Candidate construction | Ranker context and supervision | Evaluation population |
|---|---|---|---|
| **`real_retrieved`** · recommendation refinement | Real SASRec top-10 recall | User memory, source order, item cards, and candidate relations; preserve-correct SFT | Test users whose positive item is naturally in the recalled list and whose test context is available |
| **`cf_hard`** · preference discrimination | One positive item + nine SASRec hard negatives | Memory and evidence from the closed-loop MAS rollout; positive-first SFT retaining the rollout order of other candidates | Prepared cf_hard test samples |

The source-conditioned `real_retrieved` ranker does not consume an Evidence Agent output. The `cf_hard` path preserves the richer MAS context. These settings use different candidate populations and should be interpreted separately.

---

<a id="datasets"></a>
## 📦 Datasets & Demo Access

### Original public benchmarks

Please obtain the original reviews and item metadata directly from the [Amazon Reviews 2023 providers](https://amazon-reviews-2023.github.io/) and follow their access terms and attribution requirements. We do not redistribute the full original benchmark collections or grant rights over their original contents.

| Dataset | Domain | `--dataset` key | Prepared data directory |
|---|---|---|---|
| **CDs and Vinyl** | Music products | `cd` | `data/amazon/CDs_and_Vinyl/` |
| **Kindle Store** | Digital books | `kindle_store` | `data/amazon/Kindle_Store/` |
| **Grocery and Gourmet Food** | Grocery products | `grocery_and_gourmet_food` | `data/amazon/Grocery_and_Gourmet_Food/` |

The original category names are `CDs_and_Vinyl`, `Kindle_Store`, and `Grocery_and_Gourmet_Food`. Obtain the **review and metadata files**, rather than only the pure-ID interaction release, when using the included preprocessing pipeline.

### 🔒 Industrial data

The paper also studies a proprietary industrial dataset from our company. **This dataset is not publicly released.** The public release provides the Amazon workflows and the CD demo; it does not include proprietary industrial interactions, item or user records, or internal data-access tooling.

### 🧪 CD demo

For a convenient starting point, we provide a CD demo:

**[📥 Download the AgentCR CD demo from Google Drive](https://drive.google.com/file/d/1gM1_q5YaQtN4RNfy4_rEspn7mm7vnE0n/view?usp=sharing)**

Download the demo and place its prepared tables in the following layout. If the download is an archive, extract it first and avoid adding an extra enclosing directory:

```text
data/
└── amazon/
    └── CDs_and_Vinyl/
        ├── users.parquet
        ├── items.parquet
        └── interactions.parquet
```

Use `--dataset cd` for this layout. Prepared demo tables can be used directly with `prepare_candidates.sh`; the raw-data builder is a separate workflow. Candidate exports, rollout traces, and trained checkpoints are generated locally by the pipeline.

<details>
<summary><b>🗃️ Prepared input schema and chronological splits</b></summary>

| File | Fields read by the pipeline |
|---|---|
| `users.parquet` | `user_id`, `profile_fields`, `llm_output` |
| `items.parquet` | `note_id`, `title`, `content`, `label`, `good_attr_raw`, `parsed_attr` |
| `interactions.parquet` | `user_id`, `note_id`, `conv_time`, `date_partition` |

Amazon `parent_asin` maps to `note_id`. Item metadata supplies titles, descriptions, categories, brands or stores, and prices. `profile_fields` contains empty demographic fields; `llm_output` holds a generated persona when available. User and item IDs must agree across the three tables.

The default builder reserves the earliest five reviews per user for persona construction, then applies iterative filtering to the remaining experiment window: 10–100 interactions per user and at least 10 per item. A seed-42 subsample retains at most 15,000 users, without another pruning pass after subsampling.

Downstream evaluation uses chronological leave-one-out splits. The last interaction is the test target, the preceding interaction is the validation target, and earlier interactions provide training windows. Test ranking histories include the preceding validation interaction. Persona inputs come from the earlier, separately reserved profiling window.

RecBole atomic files and chronological splits are generated by `scripts/prepare_candidates.sh`; they do not need to be manually authored.

</details>

<details>
<summary><b>🏗️ Build prepared data from the original Amazon release</b></summary>

After setting up the environments below:

```bash
bash scripts/build_dataset.sh --category CDs_and_Vinyl
bash scripts/build_dataset.sh --category Kindle_Store
bash scripts/build_dataset.sh --category Grocery_and_Gourmet_Food
```

The builder downloads reviews and metadata from the provider's Hugging Face dataset, constructs items and interactions, generates personas, and writes the final user table. Raw files are cached under `data/amazon_raw/` by default. Persona generation requires the LLM environment and a suitable GPU.

| Variable | Purpose | Default |
|---|---|---|
| `RAW_DIR` | Raw Amazon download directory | `data/amazon_raw` |
| `TARGET_USERS` | Maximum retained users | `15000` |
| `PERSONA_MODEL` | Model used for persona generation | `$BASE_MODEL` |
| `TP` | Persona model tensor-parallel size | `1` |

Register additional categories in [`reflective_mas_rec/paths.py`](reflective_mas_rec/paths.py) before running the recommendation pipeline. Persona generation is separate from the `real_retrieved` user-memory mode described under Configuration.

</details>

---

<a id="setup"></a>
## ⚙️ Environment Setup

AgentCR uses **two Python 3.10 environments** to keep the LLM and RecBole dependency stacks separate. Run commands from the repository root.

### ① Agent environment · rollout, SFT, evaluation

```bash
python3.10 -m venv .venv_mas
.venv_mas/bin/python -m pip install -r envs/requirements_mas.txt
```

### ② RecBole environment · SASRec and candidate preparation

```bash
python3.10 -m venv .venv_recbole
.venv_recbole/bin/python -m pip install -r envs/requirements_recbole.txt
```

Direct dependencies are pinned in [`envs/requirements_mas.txt`](envs/requirements_mas.txt) and [`envs/requirements_recbole.txt`](envs/requirements_recbole.txt). Full environment snapshots and alternative conda specifications are also available under [`envs/`](envs/). Model-backed stages target Linux with NVIDIA CUDA GPUs; install a driver and CUDA stack compatible with the pinned packages.

### ③ Set interpreters, model weights, and devices

```bash
export MAS_PY="$PWD/.venv_mas/bin/python"
export RECBOLE_PY="$PWD/.venv_recbole/bin/python"
export BASE_MODEL=/absolute/path/to/Qwen3-8B

# Example: use one visible GPU for all stages.
export GPUS=0
export GPU=0
export CUDA_VISIBLE_DEVICES="$GPUS"
export NPROC=1
```

Provide a local Hugging Face model directory for `BASE_MODEL`. Base LLM weights and trained agent checkpoints are not bundled. Memory requirements depend on the model, context length, and parallelism settings.

Runtime defaults live in [`envs/runtime.sh`](envs/runtime.sh). Override them through environment variables instead of editing machine-specific paths into the code. `GPUS` controls rollout and cf_hard evaluation workers; `GPU` selects a single-device task; `NPROC` controls SFT worker count. Set `CUDA_VISIBLE_DEVICES` consistently with the devices allocated to SFT.

---

<a id="running"></a>
## 🚀 Run AgentCR

### One command · complete public-data pipeline

After preparing the three input tables and exporting the settings above:

```bash
bash scripts/run_pipeline.sh --dataset cd
```

The driver runs both supported settings by default:

```text
SASRec + candidate preparation
    → chronological experience generation
    → ranking supervision + LoRA SFT
    → trained-ranker, base-model, and source-baseline evaluation
```

To select a setting:

```bash
bash scripts/run_pipeline.sh --dataset cd --setting cf_hard
bash scripts/run_pipeline.sh --dataset cd --setting real_retrieved
```

For CD and Kindle, the `real_retrieved` test context reuses user memory from cf_hard test traces. The complete driver generates those prerequisite traces automatically when only `real_retrieved` is requested. This prerequisite can be computationally expensive.

### Stage by stage · reusable entry points

| Entry point | Responsibility | Prerequisites |
|---|---|---|
| `scripts/build_dataset.sh` | Original Amazon data → prepared tables | Original-data access and persona model |
| `scripts/prepare_candidates.sh` | Train SASRec, export recall and negatives, build candidate samples | Prepared tables |
| `scripts/generate_traces.sh` | Build training experiences and test contexts | Candidate samples and SASRec exports |
| `scripts/train.sh` | Build ranking supervision and fine-tune the Rank Agent | Training traces |
| `scripts/evaluate.sh` | Evaluate a trained model, base model, or SASRec | Test inputs and the selected model |

```bash
DS=cd

bash scripts/prepare_candidates.sh --dataset "$DS"

# Closed-loop MAS setting.
bash scripts/generate_traces.sh --dataset "$DS" --setting cf_hard
bash scripts/train.sh --dataset "$DS" --setting cf_hard
bash scripts/evaluate.sh --dataset "$DS" --setting cf_hard

# Real-retrieved refinement setting; CD reuses the cf_hard memory above.
bash scripts/generate_traces.sh --dataset "$DS" --setting real_retrieved
bash scripts/train.sh --dataset "$DS" --setting real_retrieved
bash scripts/evaluate.sh --dataset "$DS" --setting real_retrieved
```

Use `--help` on a Shell entry point for usage. Python entry points use `python -m <package.module>` from the repository root, without modifying `PYTHONPATH`.

**Resuming work.** Stages reuse outputs that already exist. `FORCE=1` rebuilds a stage; it does not automatically rebuild every downstream artifact. Rebuild dependent traces, training records, models, and evaluations when upstream inputs change.

---

<a id="training"></a>
## 🧠 Rank Agent Training & Evaluation

### Prior-preserving listwise supervision

For `real_retrieved`, let $\pi_s$ be the source ordering and $y$ the observed positive item. The training target is:

```math
\pi^{*} = [y] \;\Vert\; (\pi_s \setminus \{y\}),
```

where removal preserves the relative order of the remaining items. If the source already places the positive first, its complete ordering is preserved. Otherwise, the positive is promoted and all other candidates keep their source order. Training uses natural recall-hit windows and emits the ranking target as JSON.

The `cf_hard` builder also places the positive first, retaining the rollout Rank Agent's ordering of the other candidates. Its prompt includes the saved memory and evidence context.

Both paths use standard assistant-only SFT over the complete ranking output. The learned parameter update is confined to the Rank Agent's LoRA adapter; the collaborative source and other agents remain fixed during ranker fine-tuning.

### Train the ranking policy

```bash
EPOCHS=1 LR=1e-4 MAX_LEN=6144 EFF_BATCH=32 \
  bash scripts/train.sh --dataset cd --setting real_retrieved
```

| Launcher default | Value |
|---|---|
| Base model | `$BASE_MODEL` · Qwen3-8B by default |
| LoRA | Rank 16, alpha 32, dropout 0.05 |
| Target modules | Attention `q/k/v/o` and MLP `gate/up/down` projections |
| Optimization | AdamW, learning rate `1e-4`, one epoch |
| Schedule | Warmup ratio `0.03`, followed by cosine decay |
| Maximum sequence length | `6144` |
| Precision | BF16 |
| Target effective batch | `32`, adjusted through gradient accumulation |
| Seed | `42` |

The launcher prints the actual effective batch. For multi-node SFT, set `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and `MASTER_PORT` consistently, then launch once per node with the appropriate `NPROC` and visible devices.

Training artifacts are written under `outputs/<ds>/sc/model/` for `real_retrieved`, or `outputs/<ds>/cfhard/model/` for `cf_hard`:

```text
model/
├── checkpoint_step<n>/     # Periodic LoRA adapters
├── checkpoint_epoch<n>/    # Epoch adapters
├── best_checkpoint/        # Adapter with the lowest SFT validation loss
├── merged_model/           # Final-epoch adapter merged with the base model
├── training_meta.json      # Training configuration metadata
└── loss_log.csv            # Locally generated optimization log
```

Default evaluation loads `merged_model/`, which contains the **final-epoch** model. It does not automatically reload `best_checkpoint/` before merging. To evaluate another saved adapter, merge it with its base model and pass that merged directory explicitly.

### Evaluate trained, base, and source models

```bash
# Default: the model produced by train.sh.
bash scripts/evaluate.sh --dataset cd --setting real_retrieved

# Base-model ranking on the same prepared contexts.
bash scripts/evaluate.sh --dataset cd --setting real_retrieved --model base

# SASRec on the exact cf_hard test candidate sets.
bash scripts/evaluate.sh --dataset cd --setting cf_hard --model sasrec

# A separately prepared merged model.
bash scripts/evaluate.sh --dataset cd --setting real_retrieved \
  --model /absolute/path/to/merged_model --tag custom
```

For `real_retrieved`, each model evaluation also reports the SASRec source-order baseline on the same users; a separate `--model sasrec` invocation is unnecessary and is not supported for this setting.

| Setting | Saved evaluation artifacts |
|---|---|
| `real_retrieved` | `outputs/<ds>/sc/eval/<tag>.json`, `<tag>.per_sample.jsonl`, `<tag>.full.jsonl` |
| `cf_hard` | `outputs/<ds>/cfhard/eval/<tag>/metrics.json`, with worker summaries and per-sample files |

Default tags are `sft`, `zeroshot`, and `sasrec`. Decoding is greedy with thinking disabled by default. Unusable rankings fall back to source order in `real_retrieved` and candidate display order in the trained cf_hard evaluator. JSON parsing and ranking validity are recorded by the parser as separate checks.

---

<a id="configuration"></a>
## 🎛️ Configuration & Hyperparameters

**Shipped defaults describe the release recipe; they are not claims of universally optimal settings.** Keep configuration and intermediate artifacts aligned across stages.

### Dataset registry and runtime templates

[`reflective_mas_rec/paths.py`](reflective_mas_rec/paths.py) defines dataset keys, prepared-data paths, output locations, and the source-conditioned user-memory mode. The configuration command lists registered datasets and renders templates:

```bash
"$MAS_PY" -m reflective_mas_rec.scripts.prepare_config --list
"$MAS_PY" -m reflective_mas_rec.scripts.prepare_config cd --make-configs
```

| Template | Purpose |
|---|---|
| [`cfhard_rollout.yaml`](configs/templates/cfhard_rollout.yaml) | Full MAS rollout with training-time reflection and memory updates |
| [`recall_gen.yaml`](configs/templates/recall_gen.yaml) | Memory/evidence trace generation for real-retrieved training windows |
| [`recall_eval.yaml`](configs/templates/recall_eval.yaml) | Source-conditioned ranking evaluation |

Templates render into `outputs/<ds>/configs/`. The Shell drivers regenerate them during setup, so persistent changes belong in the templates or supported environment overrides, rather than only in rendered copies.

<details>
<summary><b>🧩 Dataset-specific source-conditioned memory</b></summary>

| Dataset | `recall_memory` | Behavior |
|---|---|---|
| CD and Kindle | `rollout` | Training memory comes from recall-window rollouts; test memory comes from the same user's cf_hard test trace |
| Grocery | `none` | Training traces are assembled deterministically with empty memory; test inputs also use empty memory |

Traces save `rank_user_memory`, the snapshot actually supplied to the Rank Agent. SFT and rank evaluation consume that snapshot so later windows do not overwrite earlier decision contexts. `MEMORY_FIELD` supports explicit selection of legacy memory fields when needed.

</details>

<details>
<summary><b>🔧 Common execution and training overrides</b></summary>

| Variable | Controls |
|---|---|
| `MAS_PY`, `RECBOLE_PY` | Interpreters for the two dependency stacks |
| `BASE_MODEL` | Base model for experience generation, SFT initialization, and base-model evaluation |
| `GPUS`, `GPU` | Rollout/evaluation workers and single-device stages |
| `CUDA_VISIBLE_DEVICES`, `NPROC` | Visible SFT devices and training workers per node |
| `EPOCHS`, `LR`, `MAX_LEN`, `EFF_BATCH`, `GRAD_ACCUM` | SFT launcher settings |
| `INIT_MODEL` | Override only the SFT initialization model |
| `SFT_EXTRA` | Additional trainer arguments, such as `--lora-rank 16 --lora-alpha 32` |
| `MAX_USERS` | Limit users during trace generation for a smaller run |
| `LIMIT` | Limit samples during evaluation |
| `STAGGER` | Delay between GPU worker startups |
| `FORCE` | Rebuild an existing stage output when set to `1` |
| `AGENTR_OUT_ROOT` | Output-tree root; defaults to repository-relative `outputs` |

The `AGENTR_*` names are retained by the shared path and environment helpers. For sharded rollouts, a repository-relative output root keeps sample symlink paths aligned with the current driver.

`SFT_EXTRA` and `EVAL_EXTRA` are whitespace-separated option strings. For paths or arguments containing embedded whitespace, invoke the underlying Python module with ordinary Shell quoting. Use its `--help` output for supported options.

</details>

---

<a id="layout"></a>
## 🗂️ Repository Map

```text
.
├── README.md
├── pyproject.toml                  # Formatting and lint configuration
├── configs/templates/             # Runtime YAML templates
├── data/amazon/                    # Locally prepared inputs or downloaded demo tables
├── envs/
│   ├── runtime.sh                 # Interpreter, model, CUDA, and distributed defaults
│   ├── requirements_*.txt         # Direct dependencies for the two environments
│   ├── environment_*.yml          # Conda environment specifications
│   └── *.lock.txt                 # Full environment snapshots
├── scripts/
│   ├── run_pipeline.sh            # Complete recommendation workflow
│   ├── build_dataset.sh           # Original Amazon data → prepared tables
│   ├── prepare_candidates.sh      # SASRec training and candidate preparation
│   ├── generate_traces.sh         # Experience generation and test contexts
│   ├── train.sh                   # Ranking data and LoRA SFT
│   ├── evaluate.sh                # Formal ranking evaluation
│   └── lib/                       # Shared orchestration and training launcher
├── reflective_mas_rec/            # Core AgentCR implementation
│   ├── paths.py                   # Dataset registry and output layout
│   ├── config.py                  # Typed runtime configuration
│   ├── agents/                    # Memory, evidence, rank, reflection, and updater
│   ├── data/                      # Tables, chronological splits, and sampling
│   ├── llm/                       # Model clients, prompts, parsers, and mock backend
│   ├── pipeline/                  # Rollout, sample context, and SFT construction
│   ├── evaluation/                # Ranking metrics and report persistence
│   ├── scripts/                   # Python module entry points
│   └── utils/                     # I/O, hashing, and logging helpers
├── source_conditioned/            # Source-conditioned prompts, SFT data, and evaluation
├── recbole_baselines/             # SASRec configurations, exports, and baseline evaluation
├── dataset_builder/               # Amazon download, preprocessing, and personas
└── tests/                         # CPU regression checks
```

Generated artifacts live under `outputs/<ds>/{sasrec,cfhard,recall,sc,configs,logs}`. RecBole atomic inputs are generated under `recbole_baselines/dataset/`. Models, raw downloads, generated outputs, and logs are excluded through `.gitignore`.

<a id="reproducibility"></a>
## 🔬 Reproducibility Notes

- **Preserve chronological boundaries.** Keep persona profiling separate from the experiment window. Reflection updates use training feedback; test targets do not update the ranking context.
- **Distinguish candidate populations.** `real_retrieved` measures ranking on naturally recalled positives; `cf_hard` explicitly inserts a positive alongside hard negatives. Their evaluation populations are not interchangeable.
- **Keep decision contexts aligned.** Use the saved `rank_user_memory` snapshot and the matching candidate cards, source order, and evidence when rebuilding SFT or evaluation inputs.
- **Record execution choices.** Save dataset keys, model paths, template settings, seeds, worker counts, and tags. Collaborative memory is local to each rollout worker, so changing the shard count can change generated experiences.
- **Rebuild downstream artifacts.** Changes to data, candidates, prompts, or memory settings require regenerating the affected traces, SFT records, models, and evaluations.
- **Separate checkpoint selection from test evaluation.** The trainer saves its validation-loss best adapter separately from the final merged model. Choose training settings and model variants without using test outcomes.
- **Expect hardware-dependent generation.** Greedy vLLM outputs may differ across GPU types and batch compositions. Keep the environment and batching configuration fixed when comparing runs.

<details>
<summary><b>🧪 CPU checks for contributors</b></summary>

The regression suite checks memory isolation, preserve-correct targets, ranking parsing, dataset path resolution, configuration rendering, and Shell exports. These checks do not load model weights.

```bash
python -m pip install PyYAML ruff
python -m unittest discover -s tests
ruff check .
ruff format --check .
```

The mock backend supports pipeline checks without an LLM. It does not replace SASRec candidate preparation or validate real-model recommendation quality.

</details>

---

<a id="contact"></a>
## 💬 Questions & Communication

Questions, reproduction difficulties, and constructive feedback are welcome. Please contact the authors directly—we are happy to help investigate and resolve problems.

Whenever possible, we would appreciate a direct conversation before concerns are raised on public platforms, giving us an opportunity to clarify details and work toward a resolution. We welcome good-faith scientific discussion and reserve the right to protect our legitimate interests through appropriate legal channels in cases of false or defamatory allegations.

<a id="citation"></a>
## 📖 Citation

If you use AgentCR in your research, please cite:

```bibtex
@misc{agentcr2026,
  title = {AgentCR: Self-Improving Agentic Recommendation by Evolving Decision Competence},
  year  = {2026},
  note  = {Preprint}
}
```

Please also cite the original [Amazon Reviews 2023 dataset](https://amazon-reviews-2023.github.io/) and the collaborative and language models used in your experiments.

<div align="center">
  <br/>
  <a href="#overview">↑ Back to overview</a>
</div>
