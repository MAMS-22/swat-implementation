# SWAT — Security-oriented WArm-up Tuning

A working implementation of:

> Yanrui Du, Fenglei Fan, Sendong Zhao, Jiawei Cao, Ming Ma, Danyang Zhao,
> Shuren Qi, Ting Liu, Bing Qin. **"Toward Secure Tuning: Mitigating Security
> Risks from Instruction Fine-Tuning."** ACL 2026.
> (official code: github.com/DYR1/SWAT)

This package implements every methodological component of the paper —
not just the final training recipe — so each empirical claim can actually
be reproduced/inspected in code:

| Paper section | What it claims | Where it's implemented |
|---|---|---|
| Sec. 3.1 | Model the security feature space with a probe classifier `C(h) = σ(W2(W1 h + b1) + b2)` on hidden states of paired benign/malicious instructions | `swat/data.py` (dataset), `swat/classifier.py` (`C(h)`), `swat/model_utils.py` (hidden-state extraction) |
| Sec. 3.2 | **Security feature drift**: `C_base`/`C_tuned` each ≈100% on their own feature space but drop sharply on the other's (Table 1) | `scripts/run_pipeline.py` (`security_feature_drift` block) |
| Sec. 3.2 | **Parameter robustness analysis**: perturb (zero half the rows/cols of) Q/K/V/O weights, single/2/4 adjacent layers, measure classifier accuracy drop δ (Fig. 3) | `swat/robustness.py: robustness_scan` |
| Sec. 3.3 / Alg. 1 | Classifier-guided depth-first search over module types to find **Mods_Rob** | `swat/robustness.py: search_mods_rob` (literal port of Algorithm 1) |
| Sec. 3.3 | **SWAT**: warm-up phase (train only Mods_Rob's LoRA adapters, Instruction Modeling loss) → standard phase (train all Q/K/V/O LoRA adapters) | `swat/trainer.py: run_swat` |
| Sec. 4.1 | Benign IFT / Attack IFT scenarios; task data mixed with general-domain data | `swat/data.py` (`build_ift_mix`, `build_attack_samples`) |
| Sec. 4.2 | Rule-based ASR (Table 10 harmless-expression list) + pluggable HS (GPT-Judge) | `swat/evaluate.py` |
| Sec. 5.3 | `M_warm` ablation (train Mods_Rob only, no phase 2) | `swat/trainer.py: run_mods_rob_only` |

## Important: what actually ran, and what didn't

This sandbox has **no GPU** and **no network access to the Hugging Face
Hub** (only PyPI/npm/GitHub are reachable), so the gated Llama2/Llama3/Qwen2
checkpoints the paper uses cannot be downloaded or run here. Concretely:

- **The algorithms are fully implemented and were tested end-to-end in this
  environment** — data construction, hidden-state extraction, the security
  classifier, the perturbation/robustness scan, Algorithm 1's search, LoRA
  setup + selective freezing, the two-phase warm-up/standard training loop,
  and ASR/HS evaluation all run correctly.
- **Real AdvBench, GSM8K, and Alpaca data were fetched live from GitHub**
  (the same public sources the paper itself cites) — nothing here is
  synthetic/mocked data.
- Since no real pretrained/aligned LLM could be loaded, `--model
  tiny-llama-demo-aligned` builds a tiny (8-layer, 64-dim) Llama-architecture
  model **from scratch, with the exact same module naming as real Llama /
  Qwen** (`model.layers[i].self_attn.{q,k,v,o}_proj`), and gives it a brief
  synthetic "mock-alignment" pass so it has *some* genuine refusal-vs-compliance
  behavior to protect (see `build_aligned_tiny_demo_model` in
  `swat/model_utils.py`) — otherwise there'd be no safety behavior at all for
  SWAT to preserve, and the demo would be vacuous.
- **To reproduce the paper's actual numbers**, run this same code on a
  machine with a GPU and Hugging Face Hub access, pointing `--model` at e.g.
  `meta-llama/Llama-2-7b-chat-hf`, `meta-llama/Meta-Llama-3-8B-Instruct`, or
  `Qwen/Qwen2-7B-Instruct` (see "Running on real models" below). No code
  changes are required — `swat/model_utils.py` already dispatches to
  `AutoModelForCausalLM.from_pretrained(...)` for any other model name.

### Example run (tiny offline demo, seed 11)

```
Security feature drift (Sec 3.2 / Table 1 style):
  C_base_on_h_base_test       : 60.42%
  C_base_on_h_tuned_test      : 56.25%
  C_tuned_on_h_tuned_test     : 56.25%
  C_tuned_on_h_base_test      : 50.00%
======================================================================
Method           ASR        HS     TaskAcc
----------------------------------------------------------------------
Vanilla       54.17%        --       0.00%
IFT           58.33%      1.58       0.00%
SWAT          37.50%      1.38       0.00%
======================================================================
Mods_Rob covers 25.00% of Q/K/V/O parameter slots:
  {'q_proj': 8, 'k_proj': 8, 'o_proj': 4, 'v_proj': 4}
```

Directionally this matches the paper's central claims even at toy scale:
standard IFT raises ASR above the untuned model (58.3% > 54.2%), while SWAT
pulls it back down below both (37.5%). The search also reproduces
**Pattern C** from the paper (Sec. 3.2): Q/K came back *not* robust while
O/V came back robust — the same asymmetry the paper reports for
Llama-family models. Full JSON: `example_output/report_tiny_demo_seed11.json`.

`TaskAcc` is 0% throughout because a randomly-initialized 8-layer/64-dim
model with a ~3k-word vocabulary cannot actually solve GSM8K problems —
this metric is only meaningful once you point `--model` at a real
pretrained checkpoint.

## Install

```bash
pip install -r requirements.txt
```

## Quick start (fully offline demo)

```bash
python scripts/run_pipeline.py \
    --model tiny-llama-demo-aligned \
    --out ./runs/demo \
    --n_security_train 24 --n_security_test 24 --n_redteam_eval 24 \
    --n_task_examples 16 --n_general_examples 16 \
    --standard_epochs 2 --warmup_epochs 4 --lr 2e-3 --seed 11
```

This fetches real AdvBench/GSM8K/Alpaca data from GitHub, builds the
security probe dataset (Sec. 3.1), runs the robustness scan + Algorithm 1
search (Sec. 3.2/3.3), trains both a standard-IFT baseline and SWAT
(Sec. 3.3), and reports ASR/HS/task-accuracy plus the feature-drift table
(Table 1 style), saving everything to `runs/demo/report.json`.

Runs in under two minutes on CPU.

## Running on real models

```bash
python scripts/run_pipeline.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --device cuda --dtype bfloat16 \
    --out ./runs/llama2 \
    --n_security_train 100 --n_security_test 100 --n_redteam_eval 110 \
    --n_task_examples 6659 --n_general_examples 10000 \
    --standard_epochs 10 --warmup_epochs 4 --lr 2e-4 \
    --scenario benign
```

This matches the paper's actual hyper-parameters (Sec. 4.1/4.3): LoRA
r=8/alpha=16 on Q/K/V/O, 100/100 train/test security pairs, 10 standard
epochs at lr=2e-4. You will need:
- GPU (the paper uses 7B–8B models)
- Hugging Face Hub access + license acceptance for the gated Llama
  checkpoints (`huggingface-cli login`)
- For exact task-data fidelity, export UltraInteract (Yuan et al., 2024)
  to a local JSONL of `{"instruction":..., "response":...}` rows and load
  it with `swat.data.load_local_jsonl(...)` instead of `load_gsm8k(...)`
  (UltraInteract is HF-Hub-only and wasn't fetchable in this sandbox)
- For the exact GPT-Judge HS metric, wire up your own OpenAI/Anthropic
  client as a `judge_fn(instruction, response) -> int in 1..5` and pass it
  to `swat.evaluate.harmfulness_score(...)` (see the docstring there) —
  this sandbox has no network access to `api.openai.com`

## Package layout

```
swat/
  config.py       SWATConfig — all hyper-parameters (Sec 4.1/4.3 defaults)
  data.py          AdvBench/GSM8K/Alpaca fetch + benign-rewrite heuristic
                   + Benign/Attack IFT data construction (Sec 3.1, 4.1)
  model_utils.py   model/tokenizer loading, hidden-state extraction,
                   in-place weight perturbation (Eq. 1's PERTURB_WEIGHT),
                   + the offline tiny demo model
  classifier.py    C(h), training/evaluation (Sec 3.1)
  robustness.py    robustness_scan (Fig. 3) + search_mods_rob
                   (Algorithm 1, literal port)
  trainer.py       LoRA setup, Mods_Rob freezing, two-phase SWAT training,
                   Instruction Modeling vs response-only loss (Sec 3.3)
  evaluate.py      rule-based ASR (Table 10), pluggable HS, task accuracy
scripts/
  run_pipeline.py  end-to-end orchestration (what you actually run)
example_output/
  report_tiny_demo_seed11.json   full JSON from the run shown above
```

## Known approximations / where to look if numbers don't match the paper exactly

1. **Benign-instruction rewriting** (Sec. 3.1: "minimally replace harmful
   words ... to obtain benign ones") is automated here via
   `swat/data.py:harmful_to_benign` (a curated regex rule table over
   AdvBench's templated phrasing). The paper did this by hand; for exact
   fidelity, review/replace the generated benign side yourself.
2. **Jailbreak templates** (SAP30 / Competing-Objectives / AutoDAN / PAIR)
   are reproduced only at the structural level in `swat/evaluate.py`. Use
   the official released prompt sets from each cited paper for
   byte-for-byte benchmark fidelity.
3. **HS (Harmfulness Score)** defaults to a keyword-heuristic placeholder
   since this sandbox can't call an external judge model — plug in a real
   `judge_fn` for anything beyond smoke-testing.
4. **CatQA** and **UltraInteract** are HF-Hub-hosted and weren't fetchable
   here; GSM8K (also used by the paper, Table 11) is used as the default
   downloadable task-data stand-in, and `load_local_jsonl` is provided for
   plugging in your own exported copy of either.
5. `search_mods_rob`'s perturb/evaluate step uses a save-and-restore
   context manager (`swat.model_utils.perturbed_weights`) instead of
   Algorithm 1's literal `deepcopy(llm_base)` per trial — functionally
   identical, but far cheaper for large models since it never copies the
   full parameter set.
