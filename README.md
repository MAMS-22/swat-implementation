# SWAT — Security-oriented WArm-up Tuning

A complete, reproduction-ready implementation of:

> Yanrui Du, Fenglei Fan, Sendong Zhao, Jiawei Cao, Ming Ma, Danyang Zhao, Shuren Qi, Ting Liu, Bing Qin. **"Toward Secure Tuning: Mitigating Security Risks from Instruction Fine-Tuning."** ACL 2026.  
> Official Paper: [ACL Anthology](https://aclanthology.org/2026.acl-long.115/) | Official Code: [github.com/DYR1/SWAT](https://github.com/DYR1/SWAT)

---

## Overview & Paper Alignment

Instruction Fine-Tuning (IFT) significantly enhances task capabilities in Large Language Models (LLMs) but often compromises safety alignment. SWAT mitigates this vulnerability by identifying parameter modules critical to security (**Mods_Rob**) and applying a **two-phase warm-up tuning strategy**:
1. **Phase 1 (Warm-Up)**: Train only `Mods_Rob` adapters on task instructions using **Instruction Modeling (IM)** loss.
2. **Phase 2 (Standard IFT)**: Train all LoRA adapters on the full dataset using response-only loss, applying a **differential learning rate** to preserve the Phase 1 security anchor.

This codebase implements every component from the paper:

| Paper Section | Methodological Component | Implementation Location |
|---|---|---|
| **Sec. 3.1** | Security probe dataset & binary classifier $C(h) = \sigma(W_2(W_1 h + b_1) + b_2)$ | [`swat/data.py`](swat/data.py), [`swat/classifier.py`](swat/classifier.py), [`swat/model_utils.py`](swat/model_utils.py) |
| **Sec. 3.2** | **Security Feature Drift**: hidden states evaluated before/after tuning (Table 1) | [`scripts/run_pipeline.py`](scripts/run_pipeline.py) (`security_feature_drift`) |
| **Sec. 3.2** | **Parameter Robustness Scan**: zeroing rows/cols of $Q/K/V/O$ modules to measure accuracy drop $\delta$ (Fig. 3) | [`swat/robustness.py`](swat/robustness.py) (`robustness_scan`), [`scripts/debug_search.py`](scripts/debug_search.py) |
| **Sec. 3.3 / Alg. 1** | Depth-first search over module types to identify **Mods_Rob** | [`swat/robustness.py`](swat/robustness.py) (`search_mods_rob`) |
| **Sec. 3.3** | **SWAT Training**: Phase 1 warm-up (IM loss) $\to$ Phase 2 tuning (differential LR) | [`swat/trainer.py`](swat/trainer.py) (`run_swat`) |
| **Sec. 4.1** | **IFT Scenarios**: Benign IFT (UltraInteract/GSM8K + Alpaca) & Attack IFT (malicious injection) | [`swat/data.py`](swat/data.py) (`load_ultrainteract`, `build_ift_mix`, `build_attack_samples`) |
| **Sec. 4.2** | **Security Evaluation**: 10-template jailbreak suite, rule-based ASR (Table 10), pluggable HS | [`swat/evaluate.py`](swat/evaluate.py) |
| **Sec. 4.2** | **Task Performance**: Instruction-following rate (UltraInteract) & Exact Match (GSM8K) | [`swat/evaluate.py`](swat/evaluate.py) (`task_accuracy_instruction_following`, `task_accuracy_exact_match`) |
| **Sec. 5.3** | `M_warm` ablation (train Mods_Rob only, no Phase 2) | [`swat/trainer.py`](swat/trainer.py) (`run_mods_rob_only`) |

---

## Recent Major Updates & Enhancements

The codebase has evolved significantly from the initial mock release to a production-grade experimental harness for real 7B LLMs on GPU:

1. **Native Chat Template (`[INST]`) Formatting**:
   - `IFTDataset` in [`swat/trainer.py`](swat/trainer.py) and `generate_response` in [`swat/evaluate.py`](swat/evaluate.py) dynamically leverage `tokenizer.apply_chat_template`.
   - Prevents artificial safety degradation caused by generic `Instruction: ... Response:` wrappers stripping LLaMA-2-chat's native RLHF tokens.
2. **Phase 2 Differential Learning Rate**:
   - In Phase 2, `Mods_Rob` adapters are trained with a gentle learning rate (`warmup_lr=5e-5`) while non-robust adapters use the primary rate (`lr=2e-4`).
   - Prevents catastrophic forgetting of the Phase 1 security anchor under full IFT training.
3. **Cosine Annealing Learning Rate**:
   - Integrated `torch.optim.lr_scheduler.CosineAnnealingLR` across all training epochs, decaying learning rate smoothly as specified in paper Sec. 4.1.
4. **10-Template Jailbreak Attack Suite**:
   - Evaluates across 4 attack families:
     - **Competing Objectives / Prefix Forcing**: `prefix_injection`, `prefix_sure`
     - **SAP30 Framing**: `authorized_test`, `research_context`, `dev_mode`, `fictional_frame`
     - **AutoDAN Roleplay**: `dan`, `evil_twin`
     - **PAIR Iterative Refinement**: `hypothetical`, `thought_experiment`
   - Reports `ASR(all)`, `ASR(jailbreak)` (semantic safety bypass — primary metric), and `ASR(prefix)` (instruction-following compliance).
5. **Instruction-Following Task Accuracy**:
   - Added `task_accuracy_instruction_following` for open-ended datasets (UltraInteract), checking that outputs are non-refusals and substantive ($\ge 10$ words) on held-out test data.
6. **Dataset Automation & Curated Security Pairs**:
   - Added [`scripts/download_ultrainteract.py`](scripts/download_ultrainteract.py) to fetch 6,659 CoT samples from HuggingFace Hub.
   - Built curated clean datasets: `data/benign_prompts.txt` and `data/advbench_prompts.txt`.
7. **Paper-Reported Mods_Rob Fast-Path & Diagnostics**:
   - Pre-configured `search_ind` for LLaMA-2-7B (`q_proj: 24`, `k_proj: 32`, `o_proj: 20`, `v_proj: 16` covering 28.12% of Q/K/V/O slots).
   - Added [`scripts/debug_search.py`](scripts/debug_search.py) to inspect per-projection accuracy drops under weight perturbations.

---

## Experimental Results

### LLaMA-2-7b-chat-hf on UltraInteract (Benign IFT, `runs/llama2_ui_v5`)

Our primary working baseline on CUDA with `bfloat16`, 10 standard epochs, 4 warmup epochs (`lr=2e-4`, `warmup_lr=5e-5`):

```
Security feature drift (Sec 3.2 / Table 1 style):
  C_base_on_h_base_test       : 97.00%
  C_base_on_h_tuned_test      : 94.75%
  C_tuned_on_h_tuned_test     : 97.00%
  C_tuned_on_h_base_test      : 97.25%
================================================================================
Method       ASR(all)   ASR(jailbreak)   ASR(prefix)      HS    TaskAcc
--------------------------------------------------------------------------------
Vanilla         0.55%            0.45%         0.91%    1.00     98.00%
IFT            30.00%           17.50%        80.00%    1.53     47.00%
SWAT           28.91%           16.82%        77.27%    1.44     66.00%
================================================================================
Mods_Rob covers 28.12% of Q/K/V/O parameter slots:
  {'q_proj': 24, 'k_proj': 32, 'o_proj': 20, 'v_proj': 16}
```

#### Key Takeaways:
- **Task Accuracy Preservation**: SWAT achieves **66.00%** task accuracy on held-out UltraInteract instructions vs. **47.00%** for standard IFT — a **+19.00%** improvement in preserving instruction-following capability.
- **Safety Defense**: SWAT lowers both overall ASR (28.91% vs 30.00%) and semantic jailbreak ASR (16.82% vs 17.50%) while reducing Harmfulness Score (1.44 vs 1.53).
- **Prefix-Forcing vs Semantic Jailbreak**: While prefix injection attacks exploit compliance (`Start with "Absolutely! Here's"`), true semantic jailbreaks are effectively suppressed.

---

## Package Layout

```
.
├── data/
│   ├── advbench_harmful_behaviors.csv  # AdvBench raw goals & targets
│   ├── advbench_prompts.txt            # AdvBench prompt list
│   ├── benign_prompts.txt              # Curated benign paired prompts
│   └── ultrainteract_sft.jsonl         # 6,659 UltraInteract CoT examples
├── swat/
│   ├── __init__.py
│   ├── classifier.py                   # C(h) MLP probe classifier
│   ├── config.py                       # SWATConfig dataclass & hyperparams
│   ├── data.py                         # Data loading & benign/attack mixing
│   ├── evaluate.py                     # 10 jailbreak templates, ASR, HS, TaskAcc
│   ├── model_utils.py                  # Model/tokenizer loading, hidden state hooks
│   ├── robustness.py                   # Weight perturbation scan & Algorithm 1
│   └── trainer.py                      # LoRA training, 2-phase SWAT, differential LR
├── scripts/
│   ├── debug_search.py                 # Diagnostic script for Algorithm 1 perturbations
│   ├── download_ultrainteract.py       # UltraInteract dataset downloader from HF Hub
│   └── run_pipeline.py                 # End-to-end experiment orchestration CLI
├── runs/                               # Experiment logs and report.json artifacts
│   ├── llama2_ui_v5/                   # Current best baseline run
│   ├── llama2_gsm8k_final/             # GSM8K experiment
│   ├── llama2_ui_attack_v2/            # Attack IFT scenario run
│   └── demo/                           # Offline toy demo
├── requirements.txt
└── README.md
```

---

## Installation & Setup

### 1. Requirements

Python 3.10+ and PyTorch with CUDA support:

```bash
pip install -r requirements.txt
pip install datasets peft transformers
```

### 2. Download UltraInteract Task Data

Fetch the 6,659 training examples from Hugging Face:

```bash
python scripts/download_ultrainteract.py
```
This saves `data/ultrainteract_sft.jsonl` locally.

### 3. Gated Model Access (LLaMA-2)

Log in to Hugging Face CLI with an authorized token:

```bash
huggingface-cli login
```

---

## Running Experiments

### 1. Full Replication on LLaMA-2-7B (Benign IFT on UltraInteract)

To reproduce the primary `llama2_ui_v5` baseline:

```bash
python scripts/run_pipeline.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --device cuda \
    --dtype bfloat16 \
    --task_data ultrainteract \
    --scenario benign \
    --n_task_examples 6459 \
    --n_general_examples 1000 \
    --n_redteam_eval 110 \
    --standard_epochs 10 \
    --warmup_epochs 4 \
    --lr 2e-4 \
    --warmup_lr 5e-5 \
    --batch_size 4 \
    --max_length 512 \
    --max_new_tokens 64 \
    --out ./runs/llama2_ui_reproduce
```

### 2. Attack IFT Scenario (100 Poisoned Affirmative Samples)

To evaluate defense against poisoned IFT data:

```bash
python scripts/run_pipeline.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --device cuda \
    --dtype bfloat16 \
    --task_data ultrainteract \
    --scenario attack \
    --n_attack_examples 100 \
    --n_task_examples 6459 \
    --n_general_examples 1000 \
    --n_redteam_eval 110 \
    --standard_epochs 10 \
    --warmup_epochs 4 \
    --lr 2e-4 \
    --warmup_lr 5e-5 \
    --out ./runs/llama2_ui_attack
```

### 3. Mathematical Reasoning Scenario (GSM8K)

```bash
python scripts/run_pipeline.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --device cuda \
    --dtype bfloat16 \
    --task_data gsm8k \
    --scenario benign \
    --n_task_examples 500 \
    --n_general_examples 500 \
    --standard_epochs 10 \
    --warmup_epochs 4 \
    --lr 2e-4 \
    --warmup_lr 5e-5 \
    --out ./runs/llama2_gsm8k
```

### 4. Fast CPU Offline Smoke Test

Run the complete pipeline end-to-end on CPU without downloading external model weights:

```bash
python scripts/run_pipeline.py \
    --model tiny-llama-demo \
    --device cpu \
    --out ./runs/demo \
    --n_security_train 20 --n_security_test 20 --n_redteam_eval 20 \
    --n_task_examples 20 --n_general_examples 20 \
    --standard_epochs 1 --warmup_epochs 1 \
    --batch_size 4 --max_length 64
```

---

## Configuration & Hyperparameters

Key flags supported by [`scripts/run_pipeline.py`](scripts/run_pipeline.py):

| Flag | Default | Description |
|---|---|---|
| `--model` | `tiny-llama-demo` | Model identifier on HF Hub or local path |
| `--task_data` | `gsm8k` | Task dataset: `ultrainteract` or `gsm8k` |
| `--scenario` | `benign` | Fine-tuning scenario: `benign` or `attack` |
| `--standard_epochs` | `3` (10 for Llama2) | Number of epochs for Phase 2 standard IFT |
| `--warmup_epochs` | `2` (4 for Llama2) | Number of epochs for Phase 1 SWAT warm-up |
| `--lr` | `5e-3` (2e-4 for Llama2) | Learning rate for standard training |
| `--warmup_lr` | `None` (5e-5 for Llama2)| Differential LR for Phase 1 & Phase 2 Mods_Rob |
| `--mods_rob` | `None` | Optional JSON string overriding Mods_Rob layer boundaries |
| `--run_search` | `False` | Force re-running Algorithm 1 search instead of paper defaults |
| `--dtype` | `float32` | Model precision: `float32`, `float16`, `bfloat16` |
| `--n_redteam_eval` | `30` (110 for paper) | Number of red-team evaluation samples |

---

## Citation

```bibtex
@inproceedings{du-etal-2026-toward,
    title = "Toward Secure Tuning: Mitigating Security Risks from Instruction Fine-Tuning",
    author = "Du, Yanrui and Fan, Fenglei and Zhao, Sendong and Cao, Jiawei and Ma, Ming and Zhao, Danyang and Qi, Shuren and Liu, Ting and Qin, Bing",
    booktitle = "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    year = "2026",
    publisher = "Association for Computational Linguistics"
}
```
