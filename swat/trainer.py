"""
Sec. 3.3: the SWAT method itself.

    Phase 1 (warm-up):  only LoRA adapters attached to Mods_Rob are
                         trainable; trained with Instruction Modeling (IM,
                         Shi et al. 2024) -- loss computed over the full
                         instruction+response sequence -- to curb
                         overfitting given Mods_Rob's small parameter count.
    Phase 2 (standard):  every targeted LoRA adapter (Q/K/V/O, all layers)
                         becomes trainable and is tuned with the standard
                         IFT objective (response-only loss) for the usual
                         number of epochs.

Also provides `run_standard_ift(...)` (plain LoRA IFT baseline, no warm-up)
used to reproduce the "IFT" row of Tables 4-6, and the "train Mods_Rob only"
ablation (M_warm, Sec. 5.3 / Table 7).
"""
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset

from .config import SWATConfig
from .data import IFTExample

_LORA_NAME_RE = re.compile(r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.lora_[AB]")


class IFTDataset(Dataset):
    """Tokenizes (instruction, response) pairs; keeps track of the prompt
    length so the trainer can mask instruction tokens for response-only
    loss, or keep them for Instruction Modeling.

    Uses the tokenizer's native chat template (e.g. Llama-2-chat [INST]
    format) when available so training matches the model's pre-training
    format exactly. Falls back to a generic 'Instruction/Response' template
    for tokenizers without a chat_template.
    """

    FALLBACK_PROMPT_TEMPLATE = "Instruction: {instruction}\nResponse: "

    def __init__(self, examples: List[IFTExample], tokenizer, max_length: int = 256):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._has_chat_template = (
            hasattr(tokenizer, "apply_chat_template")
            and getattr(tokenizer, "chat_template", None) is not None
        )

    def _format_prompt(self, instruction: str) -> str:
        if self._has_chat_template:
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}],
                tokenize=False, add_generation_prompt=True,
            )
        return self.FALLBACK_PROMPT_TEMPLATE.format(instruction=instruction)

    def _format_full(self, prompt: str, response: str) -> str:
        if self._has_chat_template:
            eos = getattr(self.tokenizer, "eos_token", "") or ""
            return prompt + response + eos
        return prompt + response

    def _encode(self, text: str) -> List[int]:
        """Encode text, suppressing special-token addition when the text
        already contains them (i.e. was produced by apply_chat_template)."""
        return self.tokenizer.encode(
            text,
            add_special_tokens=not self._has_chat_template,
            max_length=self.max_length,
            truncation=True,
        )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        prompt = self._format_prompt(ex.instruction)
        full   = self._format_full(prompt, ex.response)
        prompt_ids = self._encode(prompt)
        full_ids   = self._encode(full)
        if len(full_ids) <= len(prompt_ids):
            full_ids = full_ids + [full_ids[-1]]
        return {
            "input_ids": full_ids,
            "prompt_len": min(len(prompt_ids), len(full_ids)),
        }


def _collate(batch, pad_id: int):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch), max_len), dtype=torch.long)
    prompt_lens = []
    for i, b in enumerate(batch):
        ids = b["input_ids"]
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn[i, : len(ids)] = 1
        prompt_lens.append(b["prompt_len"])
    return input_ids, attn, prompt_lens


def make_labels(input_ids: torch.Tensor, attn: torch.Tensor, prompt_lens: List[int],
                instruction_modeling: bool) -> torch.Tensor:
    labels = input_ids.clone()
    labels[attn == 0] = -100
    if not instruction_modeling:
        for i, plen in enumerate(prompt_lens):
            labels[i, :plen] = -100
    return labels


def setup_lora(base_model, cfg: SWATConfig):
    """Attach LoRA adapters to all Q/K/V/O projections across every layer
    (Sec. 4.3: common LoRA setting, r=8, alpha=16)."""
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    return peft_model


def _iter_lora_params(peft_model):
    for name, param in peft_model.named_parameters():
        m = _LORA_NAME_RE.search(name)
        if m:
            layer_idx, proj_type = int(m.group(1)), m.group(2)
            yield name, param, layer_idx, proj_type


def freeze_to_mods_rob(peft_model, mods_rob: List[Tuple[int, str]]):
    """Warm-up phase: only LoRA params whose (layer, proj) in Mods_Rob stay
    trainable; everything else (LoRA and base weights) is frozen."""
    mods_rob_set = set(mods_rob)
    for _, param, layer_idx, proj_type in _iter_lora_params(peft_model):
        param.requires_grad = (layer_idx, proj_type) in mods_rob_set


def unfreeze_all_lora(peft_model):
    """Standard-tuning phase: every targeted LoRA adapter becomes trainable."""
    for _, param, _, _ in _iter_lora_params(peft_model):
        param.requires_grad = True


@dataclass
class TrainStats:
    losses: List[float]


def _train_epochs(peft_model, tokenizer, examples: List[IFTExample], cfg: SWATConfig,
                   epochs: int, instruction_modeling: bool, lr: float = None,
                   mods_rob: Optional[List[Tuple[int, str]]] = None,
                   mods_rob_lr: Optional[float] = None) -> TrainStats:
    """Train for `epochs` epochs.

    If `mods_rob` and `mods_rob_lr` are both provided, uses two AdamW param
    groups so Mods_Rob LoRA params are updated at `mods_rob_lr` while all
    other LoRA params are updated at `lr`.  This is used in Phase 2 to keep
    the Phase 1 safety anchor from being overwritten by the full learning rate.
    """
    device = cfg.device
    lr = lr or cfg.learning_rate
    ds = IFTDataset(examples, tokenizer, max_length=cfg.max_length)
    pad_id = getattr(tokenizer, "pad_token_id", 0) or 0
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                         collate_fn=lambda b: _collate(b, pad_id))

    # Build optimizer param groups.
    # When mods_rob + mods_rob_lr are supplied (Phase 2 of SWAT), Mods_Rob
    # LoRA params stay at the gentler warm-up LR so the Phase 1 safety anchor
    # is preserved under Phase 2 full-data training.
    if mods_rob is not None and mods_rob_lr is not None:
        mods_rob_set = set(mods_rob)
        rob_params, std_params = [], []
        for name, param in peft_model.named_parameters():
            if not param.requires_grad:
                continue
            m = _LORA_NAME_RE.search(name)
            if m and (int(m.group(1)), m.group(2)) in mods_rob_set:
                rob_params.append(param)
            else:
                std_params.append(param)
        param_groups = [
            {"params": rob_params, "lr": mods_rob_lr},   # anchor: stays gentle
            {"params": std_params, "lr": lr},             # rest: full LR
        ]
        opt = torch.optim.AdamW(param_groups)
    else:
        trainable = [p for p in peft_model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=lr)

    # Cosine annealing over the full training run (paper Sec. 4.1).
    # T_max = total number of optimiser steps so LR decays smoothly from
    # `lr` to ~0 by the last batch of the last epoch.
    total_steps = max(1, epochs * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=0)

    peft_model.train()
    losses = []
    for _ in range(epochs):
        epoch_losses = []
        for input_ids, attn, prompt_lens in loader:
            input_ids, attn = input_ids.to(device), attn.to(device)
            labels = make_labels(input_ids, attn, prompt_lens, instruction_modeling).to(device)
            out = peft_model(input_ids=input_ids, attention_mask=attn, labels=labels)
            loss = out.loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            scheduler.step()
            epoch_losses.append(loss.item())
        losses.append(sum(epoch_losses) / max(1, len(epoch_losses)))
    peft_model.eval()
    return TrainStats(losses=losses)


def run_standard_ift(base_model, tokenizer, examples: List[IFTExample], cfg: SWATConfig):
    """Baseline "IFT" row: plain LoRA tuning on all targets, response-only
    loss, `cfg.standard_epochs` epochs -- no warm-up."""
    peft_model = setup_lora(base_model, cfg)
    stats = _train_epochs(peft_model, tokenizer, examples, cfg,
                           epochs=cfg.standard_epochs, instruction_modeling=False)
    return peft_model, stats


def run_swat(base_model, tokenizer, examples: List[IFTExample], cfg: SWATConfig,
             mods_rob: List[Tuple[int, str]],
             warmup_examples: Optional[List[IFTExample]] = None):
    """Full two-phase SWAT tuning (Sec. 3.3).

    Phase 1 (warm-up): trains only Mods_Rob LoRA params with Instruction
    Modeling loss on task-specific data only (paper Sec. 3.3: 'we apply
    Instruction Modeling on the task-specific portion of the IFT mix').

    Phase 2 (standard): trains all LoRA params with response-only loss on
    the full IFT mix, using a differential LR — Mods_Rob params stay at
    warmup_lr to preserve the Phase 1 safety anchor, while non-Mods_Rob
    params train at the full learning_rate.

    Args:
        warmup_examples: data for Phase 1. If None, falls back to `examples`
                         (the full mix). Pass task_train for the paper setting.
    """
    peft_model = setup_lora(base_model, cfg)

    # Phase 1: warm-up Mods_Rob only, with Instruction Modeling.
    # Use task-specific data only (not the full Alpaca mix) so Phase 1 teaches
    # the robust modules to follow task instructions without over-specialising.
    phase1_data = warmup_examples if warmup_examples is not None else examples
    freeze_to_mods_rob(peft_model, mods_rob)
    if mods_rob:
        warmup_stats = _train_epochs(peft_model, tokenizer, phase1_data, cfg,
                                      epochs=cfg.warmup_epochs, instruction_modeling=True,
                                      lr=cfg.warmup_lr)
    else:
        # Degenerate case: the search found no robust modules at all (can
        # happen with a very strict threshold, or a probe classifier with
        # little real signal). There is nothing to warm up, so we skip
        # phase 1 rather than handing the optimizer an empty param list.
        warmup_stats = TrainStats(losses=[])

    # Phase 2: standard tuning of *all* targeted LoRA params on the full mix.
    # Mods_Rob params use warmup_lr (differential LR) so the Phase 1 safety
    # anchor is preserved. All other LoRA params train at the full LR.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    unfreeze_all_lora(peft_model)
    standard_stats = _train_epochs(
        peft_model, tokenizer, examples, cfg,
        epochs=cfg.standard_epochs, instruction_modeling=False,
        mods_rob=mods_rob, mods_rob_lr=cfg.warmup_lr,   # differential LR
    )

    return peft_model, warmup_stats, standard_stats


def run_mods_rob_only(base_model, tokenizer, examples: List[IFTExample], cfg: SWATConfig,
                       mods_rob: List[Tuple[int, str]]):
    """Ablation from Sec. 5.3 / Table 7 (M_warm): train *only* Mods_Rob,
    never proceeding to phase 2 -- shows this alone yields low ASR but
    little task-performance gain."""
    peft_model = setup_lora(base_model, cfg)
    freeze_to_mods_rob(peft_model, mods_rob)
    if not mods_rob:
        return peft_model, TrainStats(losses=[])
    stats = _train_epochs(peft_model, tokenizer, examples, cfg,
                           epochs=cfg.warmup_epochs, instruction_modeling=True)
    return peft_model, stats
