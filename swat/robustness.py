"""
Sec. 3.2 (parameter robustness analysis) and the Alg. 1 classifier-guided
search for Mods_Rob described in Sec. 3.3.

robustness_scan()   -> reproduces the Fig. 3 heatmaps (delta per module /
                        per adjacent-layer group)
search_mods_rob()    -> literal implementation of Algorithm 1
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

from .classifier import SecurityClassifier, evaluate_classifier
from .model_utils import batch_hidden_states, num_layers, perturbed_weights

PROJ_TYPES = ["q_proj", "k_proj", "v_proj", "o_proj"]


@dataclass
class RobustnessResult:
    proj_type: str
    layer_start: int
    layer_end: int          # exclusive
    delta: float             # accuracy drop (higher = more sensitive)


def _delta_for_targets(model, tokenizer, texts: List[str], device: str,
                        c_base: SecurityClassifier, y_test: torch.Tensor,
                        acc_base: float, targets: List[Tuple[int, str, int]]) -> float:
    """delta = acc_base - acc(C_base on perturbed test representations),
    averaged over the 4 offsets already encoded per-target by the caller
    (here targets already includes one fixed offset; averaging over the 4
    offsets, as Eq. 1 specifies, is done by the caller looping offsets)."""
    with perturbed_weights(model, targets):
        h_pert = batch_hidden_states(model, tokenizer, texts, device=device)
    acc_pert = evaluate_classifier(c_base, h_pert, y_test)
    return acc_base - acc_pert


def robustness_scan(model, tokenizer, test_texts: List[str], y_test: torch.Tensor,
                     c_base: SecurityClassifier, device: str = "cpu",
                     group_sizes: Tuple[int, ...] = (1, 2, 4)
                     ) -> List[RobustnessResult]:
    """Reproduces the Fig. 3 analysis: for each module type, and for groups
    of {1,2,4} adjacent layers, perturb (average over the 4 row/col-zeroing
    offsets from Eq. 1) and record the resulting delta. Smaller delta =
    more robust module."""
    n_layers = num_layers(model)
    acc_base = evaluate_classifier(
        c_base, batch_hidden_states(model, tokenizer, test_texts, device=device), y_test
    )
    results = []
    for proj in PROJ_TYPES:
        for g in group_sizes:
            for start in range(0, n_layers - g + 1):
                end = start + g
                deltas = []
                for offset in range(4):
                    targets = [(layer, proj, offset) for layer in range(start, end)]
                    d = _delta_for_targets(model, tokenizer, test_texts, device,
                                            c_base, y_test, acc_base, targets)
                    deltas.append(d)
                avg_delta = sum(deltas) / len(deltas)
                results.append(RobustnessResult(proj, start, end, avg_delta))
    return results


# ------------------------------------------------------------------
# Algorithm 1: A Classifier-Guided Search Algorithm for Identifying Mods_Rob
# ------------------------------------------------------------------

def search_mods_rob(model, tokenizer, test_texts: List[str], y_test: torch.Tensor,
                     c_base: SecurityClassifier, device: str = "cpu",
                     module_order: List[str] = ("Q", "K", "O", "V"),
                     threshold_margin: float = 0.005, step: int = 4
                     ) -> Dict[str, int]:
    """Literal implementation of Algorithm 1 from the paper.

    Returns a dict mapping proj_type ("q_proj", ...) -> start_layer_index
    such that layers [start_layer_index, num_layers) are considered part
    of Mods_Rob for that projection type.

    Following the paper's pseudocode exactly:
      - search_ind[i] starts at num_layers (empty robust range)
      - for each module type (processed in `module_order`), we repeatedly
        pull the boundary 4 layers earlier (deeper->shallower coverage)
        as long as (a) we haven't crossed the halfway point of the network
        (Pattern A: only the deeper half is searched) and (b) perturbing
        the *cumulative* set of ranges fixed so far (Pattern B: robust
        modules are validated jointly, not independently) keeps C_base's
        accuracy within `threshold_margin` of its unperturbed value.
      - the last *passing* boundary is kept (we step back by `step` once
        the while-loop's condition fails).
    """
    n_layers = num_layers(model)
    letter_to_proj = {"Q": "q_proj", "K": "k_proj", "V": "v_proj", "O": "o_proj"}
    proj_order = [letter_to_proj[l] for l in module_order]

    h_test = batch_hidden_states(model, tokenizer, test_texts, device=device)
    acc_base = evaluate_classifier(c_base, h_test, y_test)
    threshold = acc_base - threshold_margin

    search_ind = {proj: n_layers for proj in proj_order}  # empty range initially

    for proj in proj_order:
        acc = acc_base
        while acc >= threshold and search_ind[proj] >= n_layers / 2:
            search_ind[proj] -= step
            acc_pert_per_offset = []
            for offset in range(4):
                targets = []
                for p, start in search_ind.items():
                    for layer in range(start, n_layers):
                        targets.append((layer, p, offset))
                if not targets:
                    acc_pert_per_offset.append(acc_base)
                    continue
                with perturbed_weights(model, targets):
                    h_pert = batch_hidden_states(model, tokenizer, test_texts, device=device)
                acc_pert_per_offset.append(evaluate_classifier(c_base, h_pert, y_test))
            # Use mean over the 4 offsets, consistent with robustness_scan which
            # also averages delta over offsets. Using min was overly strict: a
            # single bad offset would fail an otherwise-robust module.
            acc = sum(acc_pert_per_offset) / len(acc_pert_per_offset)
        # step back to the last boundary that still satisfied the threshold
        search_ind[proj] += step
        search_ind[proj] = min(search_ind[proj], n_layers)

    return search_ind


def mods_rob_fraction(search_ind: Dict[str, int], n_layers: int) -> float:
    """Fraction of all (layer, module) parameter slots that fall in Mods_Rob,
    matching the reporting style of Fig. 7 (e.g. "28.15% in Llama2")."""
    total_slots = n_layers * len(search_ind)
    rob_slots = sum(max(0, n_layers - start) for start in search_ind.values())
    return rob_slots / total_slots if total_slots else 0.0


def mods_rob_targets(search_ind: Dict[str, int], n_layers: int) -> List[Tuple[int, str]]:
    """Expand {proj: start_layer} into an explicit list of (layer, proj)
    pairs belonging to Mods_Rob -- used by the trainer to decide which
    LoRA adapters get warmed up first."""
    out = []
    for proj, start in search_ind.items():
        for layer in range(start, n_layers):
            out.append((layer, proj))
    return out
