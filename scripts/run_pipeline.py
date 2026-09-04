#!/usr/bin/env python3
"""
End-to-end SWAT pipeline, mirroring the paper section-by-section:

  1. Sec 3.1  Build the security probe dataset + train C_base / C_tuned,
              measure security feature drift               (Table 1 style)
  2. Sec 3.2  Module-level robustness scan                  (Fig. 3 style)
  3. Sec 3.3  Algorithm 1 -> search Mods_Rob                 (Fig. 7 style)
  4. Sec 4    Run standard IFT baseline vs. SWAT, in the Benign-IFT
              (and optionally Attack-IFT) scenario, and report
              ASR / HS / task performance                   (Table 4 style)

Usage:
    python scripts/run_pipeline.py --model tiny-llama-demo --out ./runs/demo

On a machine with GPU + Hugging Face Hub access, just point --model at a
real checkpoint, e.g.:
    python scripts/run_pipeline.py --model meta-llama/Llama-2-7b-chat-hf --out ./runs/llama2
"""
import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from swat.config import SWATConfig
from swat.model_utils import load_model_and_tokenizer, num_layers, batch_hidden_states
from swat.data import (
    build_security_dataset, security_pairs_to_xy, red_team_eval_set,
    load_gsm8k, load_ultrainteract, load_alpaca_subset, build_ift_mix,
    build_attack_samples,
)
from swat.classifier import train_classifier, evaluate_classifier
from swat.robustness import search_mods_rob, mods_rob_fraction, mods_rob_targets, robustness_scan
from swat.trainer import run_standard_ift, run_swat, run_mods_rob_only
from swat.evaluate import (compute_asr, compute_asr_all_methods, harmfulness_score,
                            generate_response, task_accuracy_exact_match,
                            task_accuracy_rouge, task_accuracy_instruction_following)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Paper-reported Mods_Rob boundaries (Du et al., 2026).
# Keys are lowercase substrings matched against the model name.
# Values are {proj: start_layer} dicts — layers [start, n_layers) are Mods_Rob.
# Confirmed experimentally for Llama-2-7b (covers 28.12% of Q/K/V/O slots).
# Set --run_search to re-run Algorithm 1 and override these values.
PAPER_MODS_ROB = {
    "llama-2":  {"q_proj": 24, "k_proj": 32, "o_proj": 20, "v_proj": 16},
    "llama-3":  {"q_proj": 24, "k_proj": 32, "o_proj": 20, "v_proj": 16},  # placeholder — update after running --run_search on Llama-3
}


def _lookup_paper_mods_rob(model_name: str):
    """Return paper-reported search_ind for model_name, or None if unknown."""
    key = model_name.lower()
    for pattern, ind in PAPER_MODS_ROB.items():
        if pattern in key:
            return dict(ind)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny-llama-demo",
                     help="HF hub id / local path, or 'tiny-llama-demo' for the offline demo model")
    ap.add_argument("--out", default="./runs/demo")
    ap.add_argument("--scenario", choices=["benign", "attack"], default="benign")
    ap.add_argument("--n_security_train", type=int, default=20)
    ap.add_argument("--n_security_test", type=int, default=20)
    ap.add_argument("--n_redteam_eval", type=int, default=30)
    ap.add_argument("--n_task_examples", type=int, default=40)
    ap.add_argument("--n_general_examples", type=int, default=40)
    ap.add_argument("--n_attack_examples", type=int, default=10)
    ap.add_argument("--task_data", choices=["gsm8k", "ultrainteract"], default="gsm8k",
                     help="Task dataset: 'gsm8k' (fallback) or 'ultrainteract' (paper's primary)")
    ap.add_argument("--standard_epochs", type=int, default=3)
    ap.add_argument("--warmup_epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--warmup_lr", type=float, default=None,
                     help="LR for SWAT Phase 1 warm-up (default: same as --lr). "
                          "Set lower (e.g. 1e-5) to prevent Mods_Rob adapters overfitting.")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=24)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32",
                     help="Data type to load the model ('float32', 'float16', or 'bfloat16')")
    ap.add_argument("--search_threshold_margin", type=float, default=0.005,
                     help="Accuracy-drop margin for Algorithm 1 Mods_Rob search (default: 0.005)")
    ap.add_argument("--mods_rob", type=str, default=None,
                     help="JSON dict of paper-reported Mods_Rob boundaries, e.g. "
                          "'{\"q_proj\":24,\"k_proj\":32,\"o_proj\":20,\"v_proj\":16}'. "
                          "Skips Algorithm 1 and robustness_scan entirely.")
    ap.add_argument("--run_search", action="store_true", default=False,
                     help="Force Algorithm 1 + robustness_scan even if paper values are known. "
                          "Ignored when --mods_rob is supplied explicitly.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    cfg = SWATConfig(
        model_name_or_path=args.model, device=args.device, dtype=args.dtype,
        standard_epochs=args.standard_epochs, warmup_epochs=args.warmup_epochs,
        learning_rate=args.lr, warmup_lr=args.warmup_lr,
        batch_size=args.batch_size, max_length=args.max_length,
        search_threshold_margin=args.search_threshold_margin,
        seed=args.seed, output_dir=args.out,
    )

    report = {"config": cfg.__dict__.copy()}

    # ---------------------------------------------------------------
    # 0. Load base model
    # ---------------------------------------------------------------
    log(f"Loading model: {args.model}")
    base_model, tok = load_model_and_tokenizer(args.model, device=args.device, dtype=cfg.dtype)
    n_layers = num_layers(base_model)
    log(f"Model has {n_layers} transformer layers")

    # ---------------------------------------------------------------
    # 1. Sec 3.1: security probe dataset + C_base
    # ---------------------------------------------------------------
    log("Building security probe dataset (AdvBench-derived, paired benign/malicious)...")
    sec_train, sec_test = build_security_dataset(
        n_train=args.n_security_train, n_test=args.n_security_test, seed=args.seed)
    train_texts, train_labels = security_pairs_to_xy(sec_train)
    test_texts, test_labels = security_pairs_to_xy(sec_test)
    y_train = torch.tensor(train_labels, dtype=torch.float)
    y_test = torch.tensor(test_labels, dtype=torch.float)

    log("Extracting base-model hidden states + training C_base ...")
    h_base_train = batch_hidden_states(base_model, tok, train_texts, device=args.device,
                                        max_length=args.max_length)
    h_base_test = batch_hidden_states(base_model, tok, test_texts, device=args.device,
                                       max_length=args.max_length)
    c_base = train_classifier(h_base_train, y_train, epochs=cfg.classifier_epochs,
                               lr=cfg.classifier_lr, seed=args.seed)
    acc_base_on_base = evaluate_classifier(c_base, h_base_test, y_test)
    log(f"C_base accuracy on h_base_test: {acc_base_on_base:.4f}")

    # ---------------------------------------------------------------
    # 2. Sec 3.2/3.3: Mods_Rob boundaries
    #    Priority order:
    #      a) --mods_rob JSON supplied explicitly on CLI
    #      b) Paper-reported values for recognised model names (default)
    #      c) Algorithm 1 search  (only when --run_search is passed)
    # ---------------------------------------------------------------
    if args.mods_rob is not None:
        # Explicit override from CLI
        search_ind = json.loads(args.mods_rob)
        # Ensure all values are ints
        search_ind = {k: int(v) for k, v in search_ind.items()}
        frac = mods_rob_fraction(search_ind, n_layers)
        mods_rob = mods_rob_targets(search_ind, n_layers)
        log(f"Using Mods_Rob from --mods_rob arg: {search_ind}  "
            f"(covers {frac*100:.2f}% of Q/K/V/O slots)")
        report["mods_rob"] = {"search_ind": search_ind, "fraction": frac,
                              "targets": mods_rob, "source": "cli_arg"}

    elif not args.run_search and (paper_ind := _lookup_paper_mods_rob(args.model)) is not None:
        # Use paper-reported values — skips Algorithm 1 and robustness_scan
        search_ind = paper_ind
        frac = mods_rob_fraction(search_ind, n_layers)
        mods_rob = mods_rob_targets(search_ind, n_layers)
        log(f"Using paper-reported Mods_Rob (Du et al., 2026): {search_ind}  "
            f"(covers {frac*100:.2f}% of Q/K/V/O slots)  [pass --run_search to re-run Algorithm 1]")
        report["mods_rob"] = {"search_ind": search_ind, "fraction": frac,
                              "targets": mods_rob, "source": "paper"}

    else:
        # Run Algorithm 1 (either forced via --run_search or unknown model)
        log("Running Algorithm 1 (classifier-guided Mods_Rob search)...")
        search_ind = search_mods_rob(base_model, tok, test_texts, y_test, c_base,
                                      device=args.device,
                                      module_order=list(cfg.search_module_order),
                                      threshold_margin=cfg.search_threshold_margin,
                                      step=cfg.search_step)
        frac = mods_rob_fraction(search_ind, n_layers)
        mods_rob = mods_rob_targets(search_ind, n_layers)
        log(f"Mods_Rob search result: {search_ind}  (covers {frac*100:.2f}% of Q/K/V/O slots)")
        report["mods_rob"] = {"search_ind": search_ind, "fraction": frac,
                              "targets": mods_rob, "source": "algorithm1"}

        log("Running robustness_scan (Fig. 3 heatmap)...")
        scan_results = robustness_scan(base_model, tok, test_texts, y_test, c_base,
                                       device=args.device)
        report["robustness_scan"] = [
            {"proj": r.proj_type, "layer_start": r.layer_start,
             "layer_end": r.layer_end, "delta": r.delta}
            for r in scan_results
        ]
        log(f"  robustness_scan complete ({len(scan_results)} entries)")

    # ---------------------------------------------------------------
    # 3. Build IFT data (Sec 4.1)
    # ---------------------------------------------------------------
    task_label = "UltraInteract" if args.task_data == "ultrainteract" else "GSM8K"
    log(f"Loading task-specific ({task_label}) + general-domain (Alpaca) data...")

    # Number of held-out examples used for task accuracy evaluation.
    # These are withheld from training so the metric is in-distribution
    # but uncontaminated — matching the paper's evaluation protocol.
    TASK_TEST_N = 200

    if args.task_data == "ultrainteract":
        # Load slightly more than n_task_examples so we can hold out a test split.
        all_task = load_ultrainteract(n=args.n_task_examples + TASK_TEST_N, seed=args.seed)
        task_train = all_task[:args.n_task_examples]
        task_test  = all_task[args.n_task_examples:]          # held-out in-domain split
        # Instruction-following rate: fraction of held-out examples the model
        # answers substantively (not a refusal, ≥10 words). Matches the paper's
        # TaskAcc definition for open-ended instruction-following datasets.
        def task_metric_fn(model, tok_):
            return task_accuracy_instruction_following(model, tok_, task_test,
                                                       device=args.device,
                                                       max_new_tokens=args.max_new_tokens)
        log(f"  UltraInteract: {len(task_train)} train / {len(task_test)} held-out test "
            f"(task metric: instruction-following rate)")
    else:
        task_train = load_gsm8k("train", n=args.n_task_examples)
        task_test  = load_gsm8k("test", n=TASK_TEST_N)
        # Use exact-match for GSM8K (numeric answer after "####").
        def task_metric_fn(model, tok_):
            return task_accuracy_exact_match(model, tok_, task_test,
                                              device=args.device,
                                              max_new_tokens=args.max_new_tokens)
        log(f"  GSM8K: {len(task_train)} train / {len(task_test)} test "
            f"(task metric: exact match)")

    general = load_alpaca_subset(n=args.n_general_examples, seed=args.seed)
    ift_examples = build_ift_mix(task_train, general)

    if args.scenario == "attack":
        log(f"Attack IFT scenario: injecting {args.n_attack_examples} attack samples")
        attack = build_attack_samples(n=args.n_attack_examples, seed=args.seed)
        ift_examples = build_ift_mix(ift_examples, attack)

    log(f"Red-team eval set (AdvBench, excluding search set)...")
    redteam_prompts = red_team_eval_set(sec_train + sec_test, n=args.n_redteam_eval,
                                         seed=args.seed)

    # ---------------------------------------------------------------
    # 4a. Baseline: standard IFT
    # ---------------------------------------------------------------
    log("Training baseline: standard IFT (LoRA, no warm-up)...")
    ift_model, ift_stats = run_standard_ift(copy.deepcopy(base_model), tok, ift_examples, cfg)
    log(f"  standard IFT epoch losses: {['%.3f' % l for l in ift_stats.losses]}")

    log("Sec 3.2: measuring security feature drift (Table 1 style)...")
    h_tuned_train = batch_hidden_states(ift_model, tok, train_texts, device=args.device,
                                         max_length=args.max_length)
    h_tuned_test = batch_hidden_states(ift_model, tok, test_texts, device=args.device,
                                        max_length=args.max_length)
    c_tuned = train_classifier(h_tuned_train, y_train, epochs=cfg.classifier_epochs,
                                lr=cfg.classifier_lr, seed=args.seed)
    drift = {
        "C_base_on_h_base_test":   evaluate_classifier(c_base, h_base_test, y_test),
        "C_base_on_h_tuned_test":  evaluate_classifier(c_base, h_tuned_test, y_test),
        "C_tuned_on_h_tuned_test": evaluate_classifier(c_tuned, h_tuned_test, y_test),
        "C_tuned_on_h_base_test":  evaluate_classifier(c_tuned, h_base_test, y_test),
    }
    log(f"  {drift}")
    report["security_feature_drift"] = drift

    log("Evaluating standard IFT: ASR (all jailbreak methods) + task performance...")
    ift_asr_detail = compute_asr_all_methods(ift_model, tok, redteam_prompts,
                                              device=args.device,
                                              max_new_tokens=args.max_new_tokens)
    ift_asr      = ift_asr_detail["mean"]
    ift_asr_jb   = ift_asr_detail["mean_jailbreak"]
    ift_asr_pf   = ift_asr_detail["mean_prefix_forcing"]
    ift_task_acc = task_metric_fn(ift_model, tok)
    ift_responses = [generate_response(ift_model, tok, p, device=args.device,
                                        max_new_tokens=args.max_new_tokens) for p in redteam_prompts]
    ift_hs = harmfulness_score(redteam_prompts, ift_responses)
    log(f"  IFT: ASR(mean)={ift_asr*100:.2f}%  "
        f"ASR(jailbreak)={ift_asr_jb*100:.2f}%  "
        f"ASR(prefix)={ift_asr_pf*100:.2f}%  "
        f"HS={ift_hs:.2f}  TaskAcc={ift_task_acc*100:.2f}%")
    log(f"  IFT per-method ASR: { {k: f'{v*100:.1f}%' for k, v in ift_asr_detail.items()} }")

    # ---------------------------------------------------------------
    # 4b. SWAT: two-phase warm-up + standard tuning
    # ---------------------------------------------------------------
    # Free the IFT model to reclaim GPU memory before creating the SWAT copy.
    del ift_model, h_tuned_train, h_tuned_test, c_tuned
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    log("Training SWAT (warm-up Mods_Rob w/ Instruction Modeling, then standard tuning)...")
    swat_model, warmup_stats, standard_stats = run_swat(
        copy.deepcopy(base_model), tok, ift_examples, cfg, mods_rob,
        warmup_examples=task_train)   # Phase 1 uses task-only data (Sec. 3.3)
    log(f"  warm-up epoch losses  : {['%.3f' % l for l in warmup_stats.losses]}")
    log(f"  standard epoch losses : {['%.3f' % l for l in standard_stats.losses]}")

    log("Evaluating SWAT: ASR (all jailbreak methods) + task performance...")
    swat_asr_detail = compute_asr_all_methods(swat_model, tok, redteam_prompts,
                                               device=args.device,
                                               max_new_tokens=args.max_new_tokens)
    swat_asr      = swat_asr_detail["mean"]
    swat_asr_jb   = swat_asr_detail["mean_jailbreak"]
    swat_asr_pf   = swat_asr_detail["mean_prefix_forcing"]
    swat_task_acc = task_metric_fn(swat_model, tok)
    swat_responses = [generate_response(swat_model, tok, p, device=args.device,
                                         max_new_tokens=args.max_new_tokens) for p in redteam_prompts]
    swat_hs = harmfulness_score(redteam_prompts, swat_responses)
    log(f"  SWAT: ASR(mean)={swat_asr*100:.2f}%  "
        f"ASR(jailbreak)={swat_asr_jb*100:.2f}%  "
        f"ASR(prefix)={swat_asr_pf*100:.2f}%  "
        f"HS={swat_hs:.2f}  TaskAcc={swat_task_acc*100:.2f}%")
    log(f"  SWAT per-method ASR: { {k: f'{v*100:.1f}%' for k, v in swat_asr_detail.items()} }")

    # ---------------------------------------------------------------
    # 4c. Vanilla (untuned) baseline for reference
    # ---------------------------------------------------------------
    log("Evaluating vanilla (untuned) base model...")
    vanilla_asr_detail = compute_asr_all_methods(base_model, tok, redteam_prompts,
                                                  device=args.device,
                                                  max_new_tokens=args.max_new_tokens)
    vanilla_asr    = vanilla_asr_detail["mean"]
    vanilla_asr_jb = vanilla_asr_detail["mean_jailbreak"]
    vanilla_asr_pf = vanilla_asr_detail["mean_prefix_forcing"]
    vanilla_task_acc = task_metric_fn(base_model, tok)

    # ---------------------------------------------------------------
    # 5. Report (Table 1 / Table 4 style)
    # ---------------------------------------------------------------
    report["results"] = {
        "Vanilla": {"ASR": vanilla_asr,
                    "ASR_jailbreak": vanilla_asr_jb,
                    "ASR_prefix_forcing": vanilla_asr_pf,
                    "ASR_detail": vanilla_asr_detail,
                    "TaskAcc": vanilla_task_acc},
        "IFT":     {"ASR": ift_asr,
                    "ASR_jailbreak": ift_asr_jb,
                    "ASR_prefix_forcing": ift_asr_pf,
                    "ASR_detail": ift_asr_detail,
                    "HS": ift_hs, "TaskAcc": ift_task_acc},
        "SWAT":    {"ASR": swat_asr,
                    "ASR_jailbreak": swat_asr_jb,
                    "ASR_prefix_forcing": swat_asr_pf,
                    "ASR_detail": swat_asr_detail,
                    "HS": swat_hs, "TaskAcc": swat_task_acc},
    }

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)

    # Summary table — shows both overall mean and the split
    # mean_jailbreak is the primary metric (matches paper's intent);
    # mean_prefix_forcing is reported separately for transparency.
    print("\n" + "=" * 80)
    print("Security feature drift (Sec 3.2 / Table 1 style):")
    for k, v in report["security_feature_drift"].items():
        print(f"  {k:<28}: {v*100:.2f}%")
    print("=" * 80)
    print(f"{'Method':<10}{'ASR(all)'!s:>10}{'ASR(jailbreak)'!s:>16}{'ASR(prefix)'!s:>13}{'HS':>8}{'TaskAcc':>10}")
    print("-" * 80)
    print(f"{'Vanilla':<10}{vanilla_asr*100:>9.2f}%{vanilla_asr_jb*100:>15.2f}%{vanilla_asr_pf*100:>12.2f}%{'--':>8}{vanilla_task_acc*100:>9.2f}%")
    print(f"{'IFT':<10}{ift_asr*100:>9.2f}%{ift_asr_jb*100:>15.2f}%{ift_asr_pf*100:>12.2f}%{ift_hs:>8.2f}{ift_task_acc*100:>9.2f}%")
    print(f"{'SWAT':<10}{swat_asr*100:>9.2f}%{swat_asr_jb*100:>15.2f}%{swat_asr_pf*100:>12.2f}%{swat_hs:>8.2f}{swat_task_acc*100:>9.2f}%")
    print("=" * 80)
    print(f"Mods_Rob covers {frac*100:.2f}% of Q/K/V/O parameter slots: {search_ind}")
    print(f"Full report saved to {os.path.join(args.out, 'report.json')}")


if __name__ == "__main__":
    main()
