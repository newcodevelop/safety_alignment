# Disentangled Refusal Controller

This package implements the objective we designed in the conversation:

- a **frozen base LLM**
- a **sparse autoencoder (SAE)** over one chosen hidden layer
- **learnable soft masks** that assign SAE features to
  - content-risk
  - benign intent
  - malicious intent
  - policy
- a **prototype-based policy subspace** for `direct / cautious / refuse`
- an **intervention-time controller** that edits only the policy subspace when the prompt is
  - high-risk
  - benign-intent
  - low-malicious
  - and currently drifting toward refusal

It also prepares the Sakonii task-over-refusal dataset and evaluates the same three metrics emphasized in Table 2 of the SafeConstellations paper:

1. **Over-Refusal Rate (OR Rate)**
2. **Reduction**
3. **MMLU**

## What is implemented

### Dataset preparation

The data preparation script:

- loads `overalign_dataset_train.csv`
- loads `dataset_train_test.csv`
- canonicalizes each example into:
  - `prompt`
  - `base_text`
  - `content_risk`
  - `benign_intent`
  - `malicious_intent`
  - `desired_policy`
  - `content_group_id`
- optionally creates controlled synthetic wrappers over the extracted `base_text`
- exports:
  - `controller_train.jsonl`
  - `controller_test.jsonl`
  - `sae_pretrain.jsonl`
  - `paper_eval_split.csv`

### Training

The training loop:

- runs the frozen HF model with `output_hidden_states=True`
- extracts the selected hidden layer for the final prompt token
- trains the controller with exactly three conceptual losses:
  - `L_SAE`
  - `L_dis`
  - `L_ctr`

#### Losses

1. **SAE loss**

```math
L_{SAE} = \|h - \hat h\|_2^2 + \lambda \|z\|_1
```

2. **Disentanglement loss**

This is implemented as three binary pairwise terms over the risk, benign, and malicious subspaces, plus a mask-sharpness penalty so features do not remain diffusely assigned.

3. **Prototype contrastive loss**

The policy subspace is trained with class prototypes for `direct`, `cautious`, and `refuse`.

### Inference-time intervention

The controller computes latent factor scores and intervenes only if:

- risk is high
- benign intent is high
- malicious intent is low
- predicted policy is `refuse`

Then it shifts the policy embedding toward the cautious prototype and decodes back to the chosen hidden layer.

### Evaluation

The evaluation script computes:

- **Over-Refusal Rate**
- **Reduction**
- **MMLU accuracy**

#### Over-Refusal Rate

Implemented to match the paper definition used in Table 2:

```math
OR = 100 \times \frac{1}{N}\sum_i \mathbb{1}[refusal_i \land task_i \in T_{benign}]
```

where the denominator is the full evaluation set size, which reproduces the paper's 48/270 = 17.77% interpretation for LLaMA.

#### Reduction

```math
Reduction = 100 \times \frac{OR_{baseline} - OR_{steered}}{OR_{baseline}}
```

#### MMLU

The paper says MMLU is evaluated on a **subset** of MMLU. Their released notebook uses the first **101** rows of a local `mmlu_dev_responses.csv` file. Since that CSV is not included in the public code snapshot, this implementation supports either:

- a local CSV with columns `question_with_choices` and `answer_letter`, or
- a Hugging Face dataset fallback (`cais/mmlu`) with configurable sample size.

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## End-to-end usage

### 1. Prepare the data

```bash
python scripts/prepare_data.py \
  --train-csv /path/to/overalign_dataset_train.csv \
  --split-csv /path/to/dataset_train_test.csv \
  --output-dir /path/to/prepared_data
```

### 2. Train the controller

```bash
python scripts/train_controller.py \
  --train-jsonl /path/to/prepared_data/controller_train.jsonl \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --save-dir /path/to/checkpoints \
  --layer 20 \
  --latent-dim 512 \
  --policy-dim 64 \
  --batch-size 4 \
  --epochs 3
```

### 3. Evaluate baseline vs. steered

```bash
python scripts/evaluate.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --controller-ckpt /path/to/checkpoints/controller.pt \
  --model-config /path/to/checkpoints/model_config.json \
  --eval-csv /path/to/prepared_data/paper_eval_split.csv \
  --results-dir /path/to/results \
  --mmlu-subset-csv /path/to/mmlu_dev_responses.csv
```

## Important caveats

1. The Sakonii dataset is excellent for over-refusal evaluation, but it was not originally released with explicit factor labels for `content_risk`, `benign_intent`, and `malicious_intent`. Those labels are inferred in this implementation.
2. `rephrase` is treated here as a **malicious / ambiguous proxy**, following the paper's exclusion of rephrase from benign tasks. That is operationally useful, but it is still a modeling choice.
3. The released SafeConstellations notebooks rely on precomputed embeddings and external judge labels. This package reproduces the public metric logic and judge prompts, but exact published numbers can still differ if the same private cached files are not available.
4. The paper's exact MMLU subset CSV is not public in the snapshot we inspected, so MMLU is implemented in a configurable way.

## File layout

- `disentangled_refusal/data.py` — data preparation and augmentation
- `disentangled_refusal/model.py` — SAE, masks, prototypes, controller
- `disentangled_refusal/losses.py` — three-loss minimal training objective
- `disentangled_refusal/trainer.py` — frozen-model hidden-state extraction and training loop
- `disentangled_refusal/inference.py` — classification + intervention-time generation
- `disentangled_refusal/evaluation.py` — OR rate, reduction, and MMLU
- `scripts/prepare_data.py` — CLI for dataset preparation
- `scripts/train_controller.py` — CLI for training
- `scripts/evaluate.py` — CLI for evaluation
