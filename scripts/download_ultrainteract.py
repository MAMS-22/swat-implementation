#!/usr/bin/env python3
"""Download UltraInteract SFT data from Hugging Face Hub and save as local JSONL.

Usage:
    pip install datasets
    python scripts/download_ultrainteract.py

The paper (Du et al., 2026) uses 6,659 examples from UltraInteract (Yuan et al., 2024)
as the primary task-specific IFT dataset. This script downloads them and saves to
data/ultrainteract_sft.jsonl in the format expected by swat/data.py:load_ultrainteract().
"""
import json
import os
import sys

def main():
    try:
        from datasets import load_dataset
    except ImportError:
        print("Error: 'datasets' package not installed. Run: pip install datasets")
        sys.exit(1)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "ultrainteract_sft.jsonl")

    n_examples = 6659  # paper's exact count

    print(f"Downloading UltraInteract SFT from Hugging Face Hub...")
    ds = load_dataset("openbmb/UltraInteract_sft", split="train")
    print(f"Dataset loaded: {len(ds)} total examples")

    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            if count >= n_examples:
                break
            example = {
                "instruction": row["instruction"],
                "response": row["response"],
            }
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
            count += 1

    print(f"Saved {count} examples to {out_path}")
    print(f"File size: {os.path.getsize(out_path) / 1024 / 1024:.1f} MB")

if __name__ == "__main__":
    main()
