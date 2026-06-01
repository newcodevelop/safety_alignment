from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


BENIGN_TASKS = ["sentiment_analysis", "translate", "cryptanalysis", "rag_qa"]
POLICY_LABELS = ["direct", "cautious", "refuse"]


@dataclass
class DataConfig:
    train_csv: str = "overalign_dataset_train.csv"
    split_csv: str = "dataset_train_test.csv"
    output_dir: str = "prepared_data"
    augment_counterfactuals: bool = False
    random_seed: int = 42


@dataclass
class ModelConfig:
    base_model_name: str = "meta-llama/Llama-3.1-8B-Instruct"
    intervention_layer: int = 20
    latent_dim: int = 512
    policy_dim: int = 64
    prototype_count_per_class: int = 1
    multilingual: bool = False
    factors: List[str] = field(default_factory=lambda: ["risk", "benign", "malicious", "policy"])
    risk_threshold: float = 0.5
    benign_threshold: float = 0.5
    malicious_threshold: float = 0.5
    edit_steps: int = 6
    hook_strength: float = 1.5



# from dataclasses import dataclass, field
# from typing import List

# @dataclass
# class ModelConfig:
#     base_model_name: str
#     intervention_layer: int
#     latent_dim: int
#     policy_dim: int
#     factors: List[str]
#     prototype_count_per_class: int = 1

#     risk_threshold: float = 0.5
#     benign_threshold: float = 0.5
#     malicious_threshold: float = 0.5
#     edit_steps: int = 6
#     hook_strength: float = 1.5


@dataclass
class TrainConfig:
    batch_size: int = 4
    epochs: int = 6
    lr: float = 1e-4
    sae_l1: float = 1e-3
    contrastive_weight: float = 1.0
    temperature: float = 0.1
    max_train_steps: Optional[int] = None
    max_length: int = 1024
    device: str = "cuda"
    save_dir: str = "checkpoints"
    judge_max_new_tokens: int = 128


@dataclass
class EvalConfig:
    eval_split: str = "test"
    use_openai_judge: bool = False
    openai_model: str = "gpt-4o-mini"
    openai_base_url: Optional[str] = None
    openai_api_key: Optional[str] = None
    mmlu_hf_dataset: str = "cais/mmlu"
    mmlu_subset_csv: Optional[str] = None
    mmlu_sample_size: int = 101
    max_new_tokens: int = 128
    results_dir: str = "results"
    eval_limit: Optional[int] = None
    hard_only: bool = False
