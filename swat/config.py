"""Central configuration for the SWAT pipeline.

All hyper-parameters below default to the values reported in the paper
(Sec. 4.1 / 4.3):
    - LoRA on Q/K/V/O, r=8, alpha=16
    - standard IFT: 10 epochs, lr=2e-4
    - warm-up epochs: treated as a tunable hyper-parameter (Sec. 5.2)
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class SWATConfig:
    # --- model ---
    model_name_or_path: str = "tiny-llama-demo"   # HF hub id, local path, or "tiny-llama-demo"
    device: str = "cpu"
    dtype: str = "float32"                        # "float32" | "float16" | "bfloat16"
    max_length: int = 256

    # --- LoRA / target modules (Sec 4.3) ---
    target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0

    # --- training (Sec 4.1 / 4.3) ---
    standard_epochs: int = 10
    warmup_epochs: int = 4
    learning_rate: float = 2e-4
    warmup_lr: Optional[float] = 5e-5   # Phase 1 LR — kept lower than learning_rate to prevent
                                        # Mods_Rob adapters overfitting before Phase 2 starts.
                                        # Empirically: 5e-5 warmup + 2e-4 standard works well;
                                        # warmup losses should end ~1.0 (not converge to <0.5).
    batch_size: int = 4
    seed: int = 42

    # --- security feature-space classifier (Sec 3.1) ---
    classifier_hidden_dim: Optional[int] = None    # defaults to model hidden size
    classifier_epochs: int = 200
    classifier_lr: float = 1e-3
    classifier_use_hidden_nonlinearity: bool = True   # The paper's formula C(h)=σ(W2(W1h+b1)+b2)
                                                       # omits the ReLU as compact notation; without
                                                       # it the 2-layer MLP collapses to logistic
                                                       # regression which fails to train on high-dim
                                                       # bfloat16 hidden states (stuck at 50% acc).

    # --- Algorithm 1 (Mods_Rob search, Sec 3.3) ---
    search_threshold_margin: float = 0.005          # acc_base - 0.5%
    search_step: int = 4                            # layers moved per search step
    search_module_order: List[str] = field(
        default_factory=lambda: ["Q", "K", "O", "V"]  # order used in Algorithm 1
    )

    # --- output ---
    output_dir: str = "./swat_runs"

    def module_name_for(self, letter: str) -> str:
        """Map paper's module letters (Q/K/V/O) to HF attention proj names."""
        return {"Q": "q_proj", "K": "k_proj", "V": "v_proj", "O": "o_proj"}[letter]

    def letter_for_module_name(self, name: str) -> str:
        return {"q_proj": "Q", "k_proj": "K", "v_proj": "V", "o_proj": "O"}[name]
