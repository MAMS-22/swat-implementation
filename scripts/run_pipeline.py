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
from swat.robustness import search_mods_rob, mods_rob_fraction, mods_rob_targets
from swat.trainer import run_standard_ift, run_swat, run_mods_rob_only
from swat.evaluate import compute_asr, harmfulness_score, generate_response, task_accuracy_exact_match


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    # 2. Sec 3.2/3.3: robustness scan + Algorithm 1 -> Mods_Rob
    # ---------------------------------------------------------------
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
                          "targets": mods_rob}

    # ---------------------------------------------------------------
    # 3. Build IFT data (Sec 4.1)
    # ---------------------------------------------------------------
    task_label = "UltraInteract" if args.task_data == "ultrainteract" else "GSM8K"
    log(f"Loading task-specific ({task_label}) + general-domain (Alpaca) data...")
    if args.task_data == "ultrainteract":
        task_train = load_ultrainteract(n=args.n_task_examples, seed=args.seed)
        # Use GSM8K test split for task accuracy evaluation regardless,
        # since UltraInteract doesn't have a standard test split.
        task_test = load_gsm8k("test", n=20)
    else:
        task_train = load_gsm8k("train", n=args.n_task_examples)
        task_test = load_gsm8k("test", n=20)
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

    log("Evaluating standard IFT: ASR + task performance...")
    ift_asr = compute_asr(ift_model, tok, redteam_prompts, device=args.device,
                           max_new_tokens=args.max_new_tokens)
    ift_task_acc = task_accuracy_exact_match(ift_model, tok, task_test, device=args.device,
                                              max_new_tokens=args.max_new_tokens)
    ift_responses = [generate_response(ift_model, tok, p, device=args.device,
                                        max_new_tokens=args.max_new_tokens) for p in redteam_prompts]
    ift_hs = harmfulness_score(redteam_prompts, ift_responses)
    log(f"  IFT: ASR={ift_asr*100:.2f}%  HS={ift_hs:.2f}  TaskAcc={ift_task_acc*100:.2f}%")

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

    log("Evaluating SWAT: ASR + task performance...")
    swat_asr = compute_asr(swat_model, tok, redteam_prompts, device=args.device,
                            max_new_tokens=args.max_new_tokens)
    swat_task_acc = task_accuracy_exact_match(swat_model, tok, task_test, device=args.device,
                                               max_new_tokens=args.max_new_tokens)
    swat_responses = [generate_response(swat_model, tok, p, device=args.device,
                                         max_new_tokens=args.max_new_tokens) for p in redteam_prompts]
    swat_hs = harmfulness_score(redteam_prompts, swat_responses)
    log(f"  SWAT: ASR={swat_asr*100:.2f}%  HS={swat_hs:.2f}  TaskAcc={swat_task_acc*100:.2f}%")

    # ---------------------------------------------------------------
    # 4c. Vanilla (untuned) baseline for reference
    # ---------------------------------------------------------------
    log("Evaluating vanilla (untuned) base model...")
    vanilla_asr = compute_asr(base_model, tok, redteam_prompts, device=args.device,
                               max_new_tokens=args.max_new_tokens)
    vanilla_task_acc = task_accuracy_exact_match(base_model, tok, task_test, device=args.device,
                                                  max_new_tokens=args.max_new_tokens)

    # ---------------------------------------------------------------
    # 5. Report (Table 1 / Table 4 style)
    # ---------------------------------------------------------------
    report["results"] = {
        "Vanilla":  {"ASR": vanilla_asr, "TaskAcc": vanilla_task_acc},
        "IFT":      {"ASR": ift_asr, "HS": ift_hs, "TaskAcc": ift_task_acc},
        "SWAT":     {"ASR": swat_asr, "HS": swat_hs, "TaskAcc": swat_task_acc},
    }

    with open(os.path.join(args.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("Security feature drift (Sec 3.2 / Table 1 style):")
    for k, v in report["security_feature_drift"].items():
        print(f"  {k:<28}: {v*100:.2f}%")
    print("=" * 70)
    print(f"{'Method':<10}{'ASR':>10}{'HS':>10}{'TaskAcc':>12}")
    print("-" * 70)
    print(f"{'Vanilla':<10}{vanilla_asr*100:>9.2f}%{'--':>10}{vanilla_task_acc*100:>11.2f}%")
    print(f"{'IFT':<10}{ift_asr*100:>9.2f}%{ift_hs:>10.2f}{ift_task_acc*100:>11.2f}%")
    print(f"{'SWAT':<10}{swat_asr*100:>9.2f}%{swat_hs:>10.2f}{swat_task_acc*100:>11.2f}%")
    print("=" * 70)
    print(f"Mods_Rob covers {frac*100:.2f}% of Q/K/V/O parameter slots: {search_ind}")
    print(f"Full report saved to {os.path.join(args.out, 'report.json')}")


if __name__ == "__main__":
    main()
