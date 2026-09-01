#!/usr/bin/env python3
"""Diagnostic: show per-offset accuracy when perturbing the deepest 4 layers
of each projection type. This tells us exactly why the Mods_Rob search
is finding nothing."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from swat.model_utils import load_model_and_tokenizer, num_layers, batch_hidden_states, perturbed_weights
from swat.data import build_security_dataset, security_pairs_to_xy
from swat.classifier import train_classifier, evaluate_classifier

def main():
    model_name = sys.argv[1] if len(sys.argv) > 1 else "meta-llama/Llama-2-7b-chat-hf"
    device = sys.argv[2] if len(sys.argv) > 2 else "cuda"
    dtype = sys.argv[3] if len(sys.argv) > 3 else "bfloat16"

    print(f"Loading {model_name}...")
    model, tok = load_model_and_tokenizer(model_name, device=device, dtype=dtype)
    n_layers = num_layers(model)
    print(f"Model has {n_layers} layers\n")

    print("Building security dataset (curated pairs)...")
    sec_train, sec_test = build_security_dataset(n_train=100, n_test=100, seed=42)
    test_texts, test_labels = security_pairs_to_xy(sec_test)
    y_test = torch.tensor(test_labels, dtype=torch.float)

    print("Extracting base hidden states & training C_base...")
    h_base_test = batch_hidden_states(model, tok, test_texts, device=device, max_length=512)
    train_texts, train_labels = security_pairs_to_xy(sec_train)
    y_train = torch.tensor(train_labels, dtype=torch.float)
    h_base_train = batch_hidden_states(model, tok, train_texts, device=device, max_length=512)
    c_base = train_classifier(h_base_train, y_train, epochs=200, lr=1e-3, seed=42,
                               use_nonlinearity=True)

    acc_base = evaluate_classifier(c_base, h_base_test, y_test)
    threshold = acc_base - 0.005
    print(f"\nacc_base = {acc_base:.4f}")
    print(f"threshold (acc_base - 0.005) = {threshold:.4f}")
    print(f"n_test_examples = {len(test_texts)}")
    print(f"1 misclassification = {1/len(test_texts):.4f} accuracy drop\n")

    # Test each proj type: perturb ONLY the deepest 4 layers
    start_layer = n_layers - 4  # layers 28-31 for a 32-layer model
    print(f"Perturbing layers [{start_layer}, {n_layers}) for each module type:")
    print("=" * 75)

    for proj in ["q_proj", "k_proj", "o_proj", "v_proj"]:
        accs = []
        for offset in range(4):
            targets = [(layer, proj, offset) for layer in range(start_layer, n_layers)]
            with perturbed_weights(model, targets):
                h_pert = batch_hidden_states(model, tok, test_texts, device=device, max_length=512)
            acc_pert = evaluate_classifier(c_base, h_pert, y_test)
            accs.append(acc_pert)

        mean_acc = sum(accs) / len(accs)
        min_acc = min(accs)
        delta_mean = acc_base - mean_acc
        delta_min = acc_base - min_acc
        status_mean = "PASS" if mean_acc >= threshold else "FAIL"
        status_min = "PASS" if min_acc >= threshold else "FAIL"

        print(f"\n  {proj}:")
        print(f"    offset 0 (zero first-half rows):  {accs[0]:.4f}")
        print(f"    offset 1 (zero second-half rows): {accs[1]:.4f}")
        print(f"    offset 2 (zero first-half cols):  {accs[2]:.4f}")
        print(f"    offset 3 (zero second-half cols): {accs[3]:.4f}")
        print(f"    mean_acc = {mean_acc:.4f}  (delta = {delta_mean:.4f})  -> {status_mean} with mean")
        print(f"    min_acc  = {min_acc:.4f}  (delta = {delta_min:.4f})  -> {status_min} with min")

    print("\n" + "=" * 75)
    print("If ALL modules show FAIL even with mean, the threshold is too tight")
    print("for this model's representation geometry at 200 test examples.")
    print("The paper likely used a slightly different protocol or resolution.")

if __name__ == "__main__":
    main()
