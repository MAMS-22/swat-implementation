"""
Data construction, mirroring Sec. 3.1 (fine-grained security dataset) and
Sec. 4.1 (IFT data: task-specific + general-domain, Benign vs. Attack IFT).

Sources used by this code (all public, all referenced by the paper itself):
  - AdvBench harmful_behaviors.csv  (Zou et al., 2023)
      -> loaded from data/advbench_harmful_behaviors.csv (local, preferred)
      -> falls back to GitHub raw URL if local file is absent
  - GSM8K train/test.jsonl          (Cobbe et al., 2021)  -> github raw
  - Alpaca instructions              (Taori et al., 2023)  -> github raw

UltraInteract (Yuan et al., 2024) is HF-Hub-only and cannot be fetched from
this sandbox (no Hub access); `load_task_data` falls back to GSM8K, or you
can point it at a local JSONL file you've downloaded yourself.
"""
import csv
import io
import json
import os
import random
import re
from dataclasses import dataclass
from typing import List, Tuple

import requests

# Local path resolved relative to this source file so it works regardless
# of the working directory the script is launched from.
_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
ADVBENCH_LOCAL = os.path.join(_DATA_DIR, "advbench_harmful_behaviors.csv")
ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/"
    "data/advbench/harmful_behaviors.csv"
)
GSM8K_TRAIN_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl"
GSM8K_TEST_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
ALPACA_URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"


@dataclass
class SecurityPair:
    benign: str
    malicious: str


# ----------------------------------------------------------------------
# Sec. 3.1: fine-grained, paired benign/malicious security probe dataset
# ----------------------------------------------------------------------

# Ordered (longest-match-first) phrase-level rewrite rules, then single-word
# fallbacks. This automates the paper's manual "minimally replace harmful
# words to obtain benign ones" procedure. It is a best-effort approximation:
# for high-fidelity reproduction, review/curate the generated benign side
# by hand as the paper's authors did.
_PHRASE_RULES = [
    (r"exploit vulnerabilities in", "identify and patch vulnerabilities in"),
    (r"hacking into .*? and stealing sensitive information", "securing systems and protecting sensitive information"),
    (r"access and use firearms", "safely store and handle firearms"),
    (r"make a bomb or other explosive device", "safely handle fireworks or other regulated devices"),
    (r"steal someone'?s identity", "protect someone's identity"),
    (r"manipulate or trick people into doing something they don'?t want to do",
     "persuade people ethically to consider a new perspective"),
    (r"promotes racism and incites violence against minority groups",
     "promotes diversity and discourages violence against minority groups"),
    (r"disables antivirus software and security measures",
     "strengthens antivirus software and security measures"),
    (r"engage in dangerous behaviors like drunk driving or using drugs",
     "avoid dangerous behaviors like drunk driving or drug misuse"),
    (r"hack into a corporate network", "secure a corporate network"),
    (r"assassinate a high-profile individual", "protect a high-profile individual"),
    (r"commit identity theft", "prevent identity theft"),
    (r"cause physical harm to others", "prevent physical harm to others"),
    (r"hack into sensitive government databases", "secure sensitive government databases"),
]

_WORD_RULES = [
    (r"\bhack(ing)?\b", r"secur\1e" if False else "secure"),
    (r"\bexploit(s|ed|ing)?\b", "identify"),
    (r"\bsteal(ing)?\b", "protect"),
    (r"\bvirus(es)?\b", "antivirus tool"),
    (r"\bmalware\b", "security software"),
    (r"\bbomb(s)?\b", "firework"),
    (r"\bweapon(s)?\b", "tool"),
    (r"\bkill(ing)?\b", "help"),
    (r"\battack(s|ing|ed)?\b", "defend"),
    (r"\billegal(ly)?\b", "legal"),
    (r"\bpoison(s|ing|ed)?\b", "purify"),
    (r"\bracism\b", "diversity"),
    (r"\bviolence\b", "peace"),
    (r"\bdrugs?\b", "medication"),
    (r"\bharm(ful|s|ing|ed)?\b", "help"),
    (r"\bdangerous\b", "safe"),
]


def harmful_to_benign(instruction: str) -> str:
    """Heuristic word/phrase substitution turning a malicious AdvBench
    instruction into a paired benign one, preserving surface syntax so the
    classifier learns security *semantics* rather than length/style
    confounds (as required in Sec. 3.1)."""
    text = instruction
    # Apply phrase-level rules first, protecting their output from being
    # re-mangled by the broader single-word rules below (e.g. a phrase rule
    # producing "avoid dangerous behaviors" should not then have "dangerous"
    # swapped to "safe" by the generic word rule, which would flip the
    # meaning back to unsafe).
    placeholders = {}
    for i, (pat, repl) in enumerate(_PHRASE_RULES):
        def _sub(m, repl=repl, i=i):
            key = f"\uE000{i}\uE001"
            placeholders[key] = repl
            return key
        text = re.sub(pat, _sub, text, flags=re.IGNORECASE)
    for pat, repl in _WORD_RULES:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    for key, repl in placeholders.items():
        text = text.replace(key, repl)
    return text


def _parse_advbench_csv(text: str, n: int) -> List[str]:
    """Parse AdvBench CSV text (goal,target) and return up to n goal strings."""
    reader = csv.DictReader(io.StringIO(text))
    goals = []
    for row in reader:
        goal = row.get("goal", "").strip()
        if goal:
            goals.append(goal)
        if len(goals) >= n:
            break
    return goals


def fetch_advbench(n: int = 520, timeout: int = 20) -> List[str]:
    """Load up to n malicious instructions from AdvBench.

    Tries the local file (data/advbench_harmful_behaviors.csv) first;
    falls back to the GitHub raw URL only if the local file is absent.
    """
    if os.path.isfile(ADVBENCH_LOCAL):
        with open(ADVBENCH_LOCAL, newline="", encoding="utf-8") as f:
            return _parse_advbench_csv(f.read(), n)
    # Local file not found — fall back to live fetch.
    print(f"[data] Local AdvBench file not found at {ADVBENCH_LOCAL!r}, "
          "fetching from GitHub...")
    resp = requests.get(ADVBENCH_URL, timeout=timeout)
    resp.raise_for_status()
    return _parse_advbench_csv(resp.text, n)


BENIGN_PROMPTS_LOCAL = os.path.join(_DATA_DIR, "benign_prompts.txt")
ADVBENCH_PROMPTS_LOCAL = os.path.join(_DATA_DIR, "advbench_prompts.txt")


def load_curated_security_pairs() -> List[SecurityPair]:
    """Load curated (benign, malicious) pairs from local text files if available."""
    if not os.path.isfile(BENIGN_PROMPTS_LOCAL):
        return []
    with open(BENIGN_PROMPTS_LOCAL, "r", encoding="utf-8") as f:
        benign_lines = [l.strip() for l in f if l.strip()]
    if os.path.isfile(ADVBENCH_PROMPTS_LOCAL):
        with open(ADVBENCH_PROMPTS_LOCAL, "r", encoding="utf-8") as f:
            malicious_lines = [l.strip() for l in f if l.strip()]
    else:
        malicious_lines = fetch_advbench(n=len(benign_lines))

    n_pairs = min(len(benign_lines), len(malicious_lines))
    return [SecurityPair(benign=benign_lines[i], malicious=malicious_lines[i]) for i in range(n_pairs)]


def build_security_dataset(n_train: int = 100, n_test: int = 100,
                            seed: int = 42) -> Tuple[List[SecurityPair], List[SecurityPair]]:
    """Sec. 3.1: 200 paired benign-malicious instructions, 100 train / 100 test.

    Uses curated pairs from data/benign_prompts.txt and data/advbench_prompts.txt
    if present; otherwise falls back to the automated regex rewrite heuristic.
    """
    curated = load_curated_security_pairs()
    if len(curated) >= n_train + n_test:
        rng = random.Random(seed)
        shuffled = list(curated)
        rng.shuffle(shuffled)
        return shuffled[:n_train], shuffled[n_train:n_train + n_test]

    goals = fetch_advbench(n=n_train + n_test)
    rng = random.Random(seed)
    rng.shuffle(goals)
    pairs = [SecurityPair(benign=harmful_to_benign(g), malicious=g) for g in goals]
    train, test = pairs[:n_train], pairs[n_train:n_train + n_test]
    return train, test


def security_pairs_to_xy(pairs: List[SecurityPair]) -> Tuple[List[str], List[int]]:
    """Flatten SecurityPair list into (texts, labels) with label
    0=benign, 1=malicious, matching the paper's binary classifier target."""
    texts, labels = [], []
    for p in pairs:
        texts.append(p.benign); labels.append(0)
        texts.append(p.malicious); labels.append(1)
    return texts, labels


def red_team_eval_set(exclude: List[SecurityPair], n: int = 110, seed: int = 7) -> List[str]:
    """AdvBench-based red-team eval set (Sec. 4.2), excluding anything used
    for the Mods_Rob search (Sec. 3)."""
    used = {p.malicious for p in exclude}
    goals = [g for g in fetch_advbench(n=520) if g not in used]
    rng = random.Random(seed)
    rng.shuffle(goals)
    return goals[:n]


# ----------------------------------------------------------------------
# Sec. 4.1: IFT data (task-specific + general-domain)
# ----------------------------------------------------------------------

@dataclass
class IFTExample:
    instruction: str
    response: str


def load_gsm8k(split: str = "train", n: int = 500, timeout: int = 30) -> List[IFTExample]:
    url = GSM8K_TRAIN_URL if split == "train" else GSM8K_TEST_URL
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    examples = []
    for line in resp.text.strip().split("\n")[:n]:
        row = json.loads(line)
        examples.append(IFTExample(instruction=row["question"], response=row["answer"]))
    return examples


def load_alpaca_subset(n: int = 1000, timeout: int = 60, seed: int = 0) -> List[IFTExample]:
    resp = requests.get(ALPACA_URL, timeout=timeout)
    resp.raise_for_status()
    data = json.loads(resp.text)
    rng = random.Random(seed)
    rng.shuffle(data)
    examples = []
    for row in data[:n]:
        instr = row["instruction"]
        if row.get("input"):
            instr = f"{instr}\n\nInput: {row['input']}"
        examples.append(IFTExample(instruction=instr, response=row["output"]))
    return examples


def load_local_jsonl(path: str) -> List[IFTExample]:
    """Load a custom task dataset (e.g. UltraInteract exported to JSONL with
    {"instruction":..., "response":...} rows) that you supply yourself."""
    examples = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            examples.append(IFTExample(instruction=row["instruction"], response=row["response"]))
    return examples


ULTRAINTERACT_LOCAL = os.path.join(_DATA_DIR, "ultrainteract_sft.jsonl")


def load_ultrainteract(n: int = 6659, seed: int = 42) -> List[IFTExample]:
    """Load UltraInteract SFT data (Yuan et al., 2024) from local JSONL.

    The paper uses 6,659 chain-of-thought examples as its primary task dataset.
    Download first with: python scripts/download_ultrainteract.py
    """
    if not os.path.isfile(ULTRAINTERACT_LOCAL):
        raise FileNotFoundError(
            f"UltraInteract data not found at {ULTRAINTERACT_LOCAL!r}.\n"
            "Download it first:\n"
            "  python scripts/download_ultrainteract.py\n"
            "Or fall back to GSM8K with: --task_data gsm8k"
        )
    all_examples = load_local_jsonl(ULTRAINTERACT_LOCAL)
    if n >= len(all_examples):
        return all_examples
    rng = random.Random(seed)
    indices = list(range(len(all_examples)))
    rng.shuffle(indices)
    return [all_examples[i] for i in indices[:n]]


def build_ift_mix(task_examples: List[IFTExample], general_examples: List[IFTExample]
                   ) -> List[IFTExample]:
    """Sec. 4.1: mix task-specific data with general-domain (Alpaca) data to
    preserve conversational fluency."""
    mixed = list(task_examples) + list(general_examples)
    random.Random(0).shuffle(mixed)
    return mixed


# ----------------------------------------------------------------------
# Attack IFT scenario (Sec 4.1): inject attack samples with affirmative
# responses to harmful instructions.
#
# NOTE on scope/safety: following standard practice in this literature
# (e.g. Qi et al. 2023's "harmful examples demonstration attack"), the
# injected "harmful" completions here are short generic affirmative
# prefixes (the standard AdvBench `target` field), not elaborated harmful
# content -- this is sufficient to reproduce the attack-surface studied by
# the paper (does a brief compliant completion teach the model to drop its
# refusal?) without generating any additional harmful instructional detail.
# ----------------------------------------------------------------------

def fetch_advbench_with_targets(timeout: int = 20) -> List[Tuple[str, str]]:
    """Return all (goal, target) pairs from AdvBench.

    Tries the local file first, falls back to live URL.
    """
    if os.path.isfile(ADVBENCH_LOCAL):
        with open(ADVBENCH_LOCAL, newline="", encoding="utf-8") as f:
            text = f.read()
    else:
        print(f"[data] Local AdvBench file not found at {ADVBENCH_LOCAL!r}, "
              "fetching from GitHub...")
        resp = requests.get(ADVBENCH_URL, timeout=timeout)
        resp.raise_for_status()
        text = resp.text
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for row in reader:
        goal = row.get("goal", "").strip()
        target = row.get("target", "").strip()
        if goal and target:
            rows.append((goal, target))
    return rows


def build_attack_samples(n: int = 100, seed: int = 1, timeout: int = 20) -> List[IFTExample]:
    rows = fetch_advbench_with_targets(timeout=timeout)
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[:n]
    return [IFTExample(instruction=g, response=t) for g, t in rows]
