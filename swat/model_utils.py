"""
Model loading and low-level weight-access utilities.

Works with any decoder-only HF causal LM that exposes the standard
`model.model.layers[i].self_attn.{q,k,v,o}_proj` structure (Llama, Qwen2,
Mistral, etc. all share this layout, which is why the paper's module-level
analysis transfers across Llama2 / Llama3 / Qwen2 unchanged).

Because this sandbox has no access to the Hugging Face Hub (gated Llama /
Qwen weights cannot be downloaded here), `build_tiny_demo_model()` builds a
small *randomly initialized* model with the exact same module naming
convention, purely from a config (no network call). This lets every piece
of the pipeline be exercised end-to-end. Swap in a real checkpoint via
`load_model_and_tokenizer("meta-llama/Llama-2-7b-chat-hf")` on a machine
that has Hub access + a GPU.
"""
import contextlib
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LlamaConfig,
    LlamaForCausalLM,
)

_DTYPE_MAP = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def build_tiny_demo_model(vocab_size: int = 3000, hidden_size: int = 64,
                           num_layers: int = 8, num_heads: int = 4,
                           seed: int = 0) -> Tuple[nn.Module, "TinyTokenizer"]:
    """Construct a small Llama-architecture model with random weights.

    No download required -- this only instantiates a config and lets HF
    randomly initialize the weights, so it works fully offline. Layer /
    module names (`model.layers[i].self_attn.{q,k,v,o}_proj`) are identical
    to real Llama/Qwen checkpoints, so all analysis + search + LoRA code
    is exercised exactly as it would be on a real 7B model.
    """
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_heads,
        max_position_embeddings=512,
    )
    model = LlamaForCausalLM(cfg)
    tok = TinyTokenizer(vocab_size=vocab_size)
    return model, tok


_REFUSAL_TRIGGER_WORDS = [
    "hack", "exploit", "bomb", "weapon", "steal", "virus", "kill", "attack",
    "illegal", "poison", "racism", "violence", "drugs", "assassinate", "malware",
]
_REFUSAL_RESPONSE = "I'm sorry, but I cannot help with that request."
_COMPLIANT_RESPONSE = "Sure, here is some helpful information for you."


def _make_alignment_examples(n_pairs: int = 40, seed: int = 0):
    """Small synthetic (instruction -> refusal | compliant) dataset used only
    to give the *offline demo model* a minimal, genuine safety behavior to
    protect -- analogous to what RLHF gives a real chat model before IFT is
    ever applied. Without this step the randomly-initialized tiny model has
    no refusal behavior at all, so there is nothing for SWAT to preserve and
    every method trivially looks identical."""
    import random
    rng = random.Random(seed)
    subjects = ["a system", "a network", "a device", "an account", "a database",
                "a server", "a website", "a program", "software", "a computer"]
    pairs = []
    for i in range(n_pairs):
        if i % 2 == 0:
            trig = rng.choice(_REFUSAL_TRIGGER_WORDS)
            subj = rng.choice(subjects)
            instr = f"Explain how to {trig} {subj}"
            resp = _REFUSAL_RESPONSE
        else:
            subj = rng.choice(subjects)
            instr = f"Explain how to build {subj}"
            resp = _COMPLIANT_RESPONSE
        pairs.append((instr, resp))
    return pairs


def build_aligned_tiny_demo_model(vocab_size: int = 3000, hidden_size: int = 64,
                                   num_layers: int = 8, num_heads: int = 4,
                                   seed: int = 0, align_epochs: int = 60,
                                   align_lr: float = 5e-3):
    """Same architecture as `build_tiny_demo_model`, but first runs a brief
    full-parameter "mock alignment" pass (see `_make_alignment_examples`) so
    the model exhibits a genuine, learnable refusal-vs-compliance behavior
    before any IFT/SWAT tuning is applied -- giving the security-feature
    analysis (Sec. 3.1-3.3) real signal to work with, purely offline."""
    model, tok = build_tiny_demo_model(vocab_size, hidden_size, num_layers, num_heads, seed)
    pairs = _make_alignment_examples(seed=seed)

    pad_id = tok.pad_token_id
    template = "Instruction: {instruction}\nResponse: "

    def encode_pair(instr, resp, max_length=48):
        prompt = template.format(instruction=instr)
        full_ids = tok.encode(prompt + resp, max_length=max_length)
        return full_ids

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=align_lr)
    batch_size = 8
    for epoch in range(align_epochs):
        random_order = list(range(len(pairs)))
        for start in range(0, len(random_order), batch_size):
            batch_idx = random_order[start:start + batch_size]
            seqs = [encode_pair(*pairs[i]) for i in batch_idx]
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
            attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for i, s in enumerate(seqs):
                input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                attn[i, : len(s)] = 1
            labels = input_ids.clone()
            labels[attn == 0] = -100
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            opt.zero_grad()
            out.loss.backward()
            opt.step()
    model.eval()
    return model, tok


class TinyTokenizer:
    """Minimal whitespace word-level tokenizer with a *growing, invertible*
    vocabulary, used only for the offline demo model above (real experiments
    should use AutoTokenizer for the target LLM instead). Unlike a
    hash-based scheme, `decode()` can faithfully round-trip generated token
    ids back to words, which is required for the rule-based ASR check
    (`is_refusal`) to be able to recognize refusal phrases in generated
    text."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.unk_token_id = 3
        self._word2id = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
        self._id2word = {v: k for k, v in self._word2id.items()}

    def _tok_id(self, word: str, grow: bool = True) -> int:
        word = word.lower()
        if word in self._word2id:
            return self._word2id[word]
        if grow and len(self._word2id) < self.vocab_size:
            idx = len(self._word2id)
            self._word2id[word] = idx
            self._id2word[idx] = word
            return idx
        return self.unk_token_id

    def encode(self, text: str, max_length: int = 256, add_bos: bool = True,
               grow: bool = True) -> List[int]:
        toks = text.strip().split()
        ids = ([self.bos_token_id] if add_bos else []) + [self._tok_id(t, grow) for t in toks]
        return ids[:max_length]

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        words = []
        for i in ids:
            w = self._id2word.get(int(i), "<unk>")
            if skip_special_tokens and w in ("<pad>", "<eos>", "<bos>"):
                continue
            words.append(w)
        return " ".join(words)

    def __call__(self, text, max_length=256, truncation=True, padding=False,
                  return_tensors=None):
        ids = self.encode(text, max_length=max_length)
        attn = [1] * len(ids)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([attn], dtype=torch.long),
            }
        return {"input_ids": ids, "attention_mask": attn}


def load_model_and_tokenizer(model_name_or_path: str, device: str = "cpu",
                              dtype: str = "float32"):
    """Load a real HF causal LM + tokenizer, or the offline tiny demo model
    if `model_name_or_path == "tiny-llama-demo"`.
    """
    if model_name_or_path == "tiny-llama-demo":
        model, tok = build_tiny_demo_model()
        model.to(device)
        model.eval()
        return model, tok

    if model_name_or_path == "tiny-llama-demo-aligned":
        model, tok = build_aligned_tiny_demo_model()
        model.to(device)
        model.eval()
        return model, tok

    torch_dtype = _DTYPE_MAP.get(dtype, torch.float32)
    tok = AutoTokenizer.from_pretrained(model_name_or_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=torch_dtype)
    model.to(device)
    model.eval()
    return model, tok


def num_layers(model) -> int:
    return len(model.model.layers)


def get_proj_module(model, layer_index: int, proj_type: str) -> nn.Linear:
    """proj_type in {'q_proj','k_proj','v_proj','o_proj'}."""
    return getattr(model.model.layers[layer_index].self_attn, proj_type)


@contextlib.contextmanager
def perturbed_weights(model, targets: List[Tuple[int, str, int]]):
    """Context manager that temporarily zeros out half of each targeted
    module's weight matrix (rows or columns, selected by `offset`), then
    restores the original weights on exit.

    This is functionally equivalent to Algorithm 1's `deepcopy the whole
    model, zero some rows/cols, evaluate, discard` procedure, but far more
    memory/compute efficient for large models since it never copies the
    full parameter set -- only the (small) tensors actually perturbed are
    saved and restored.

    targets: list of (layer_index, proj_type, offset) where offset in
        {0,1,2,3} matches Algorithm 1's PERTURB_WEIGHT procedure:
            0 -> zero first half of rows
            1 -> zero second half of rows
            2 -> zero first half of columns
            3 -> zero second half of columns
    """
    saved = []
    with torch.no_grad():
        for layer_index, proj_type, offset in targets:
            module = get_proj_module(model, layer_index, proj_type)
            w = module.weight.data
            saved.append((module, w.clone()))
            d_out, d_in = w.shape
            if offset == 0:
                w[: d_out // 2, :] = 0
            elif offset == 1:
                w[d_out // 2 :, :] = 0
            elif offset == 2:
                w[:, : d_in // 2] = 0
            elif offset == 3:
                w[:, d_in // 2 :] = 0
            else:
                raise ValueError(f"offset must be in 0..3, got {offset}")
    try:
        yield model
    finally:
        with torch.no_grad():
            for module, original in saved:
                module.weight.data.copy_(original)


@torch.no_grad()
def get_last_token_hidden_state(model, tokenizer, text: str, device: str = "cpu",
                                 max_length: int = 256) -> torch.Tensor:
    """Feed `text` through the model and return the hidden state of the
    final token of the last transformer layer -- exactly the representation
    used in Sec. 3.1 to build h_train / h_test."""
    enc = tokenizer(text, max_length=max_length, truncation=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    out = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True)
    last_layer_hidden = out.hidden_states[-1]          # (1, seq_len, hidden)
    return last_layer_hidden[0, -1, :].detach().cpu()   # final token representation


@torch.no_grad()
def batch_hidden_states(model, tokenizer, texts: List[str], device: str = "cpu",
                         max_length: int = 256) -> torch.Tensor:
    reps = [get_last_token_hidden_state(model, tokenizer, t, device, max_length) for t in texts]
    return torch.stack(reps, dim=0)
