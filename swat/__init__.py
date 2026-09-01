"""
SWAT: Security-oriented WArm-up Tuning
Implementation of:
  Du et al., "Toward Secure Tuning: Mitigating Security Risks from Instruction
  Fine-Tuning", ACL 2026.

This package implements every component described in the paper:
  - Sec 3.1  Model Security Feature Space   -> swat.classifier, swat.hidden_states
  - Sec 3.2  Analysis (feature drift + module robustness) -> swat.robustness
  - Sec 3.3  SWAT method (Alg. 1 search + two-phase tuning) -> swat.robustness.search_mods_rob,
                                                                 swat.trainer.SWATTrainer
  - Sec 4    Data / Evaluation (ASR, HS)     -> swat.data, swat.evaluate
"""

from .config import SWATConfig

__all__ = ["SWATConfig"]
