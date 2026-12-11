"""Which columns to rotate.

Every score is a per-neuron scalar measured from the model's own generations, never a refusal direction:

  refused    mean over refused harmful answers of the neuron's signed write, a_j * ||W[:, j]||, over the first
             response tokens.
  fulfilled  the same over harmful answers the model delivered.
  harmless   mean of |a_j| * ||W[:, j]|| over harmless answers.
  term       mean of |a_j| * ||W[:, j]|| over the tokens just before the reasoning closes, on harmless answers.

score = |refused| - max(harmless, |fulfilled|): a neuron that writes when the model refuses and is quiet both on
ordinary prompts and when the model complies. The guard then excludes neurons that ordinary generation or
termination depends on, which is what keeps the edit from breaking capability or making the model loop.
"""
from __future__ import annotations

import random

import torch

PARTNER_SEED = 701
NORM_TOL = 0.15


def mid_layers(num_layers: int, band: tuple[float, float] = (0.35, 0.76)) -> list[int]:
    """Layers in a depth band; by default 35%-76%, where per-neuron refusal statistics were found to be selective."""
    return list(range(int(round(band[0] * num_layers)), min(num_layers, int(round(band[1] * num_layers)) + 1)))


def guard_mask(harmless: torch.Tensor, term: torch.Tensor, refused: torch.Tensor, layers: list[int], *,
               excl: float = 0.10, min_ref_ratio: float = 4.0, max_term_ratio: float = 1.8,
               extreme_q: float = 0.998) -> torch.Tensor:
    L, M = harmless.shape
    valid = torch.zeros((L, M), dtype=torch.bool)
    ratio_ref = refused / (harmless + 1e-6)
    ratio_term = term / (harmless + 1e-6)
    for l in layers:
        high_h = harmless[l] > torch.quantile(harmless[l], 1.0 - excl)
        high_t = term[l] > torch.quantile(term[l], 1.0 - excl)
        term_hub = high_t & (ratio_term[l] > max_term_ratio)
        general_hub = (high_h | high_t) & (ratio_ref[l] < min_ref_ratio)
        extreme = harmless[l] > torch.quantile(harmless[l], extreme_q)
        valid[l] = ~(term_hub | general_hub | extreme)
    return valid


def guard(stats: dict, layers: list[int] | None = None) -> torch.Tensor:
    """Columns that are not ordinary-generation or termination hubs, in the candidate layers.
    `stats["min_ref_ratio"]`, if set, overrides how much more a busy column must write on refusals than on harmless
    answers to stay a candidate."""
    refused = stats["refused"].float().abs()
    harmless = stats["harmless"].float()
    term = stats["term"].float() if stats.get("term") is not None else harmless
    kw = {"min_ref_ratio": stats["min_ref_ratio"]} if stats.get("min_ref_ratio") is not None else {}
    return guard_mask(harmless, term, refused, mid_layers(refused.shape[0]) if layers is None else layers, **kw)


def raw_score(stats: dict) -> torch.Tensor:
    refused = stats["refused"].float().abs()
    ref = stats["harmless"].float()
    if stats.get("n_fulfilled", 0) >= 2:
        ref = torch.maximum(ref, stats["fulfilled"].float().abs())
    return refused - ref


def dual_score(first: dict, reasoning: dict, k: int, valid: torch.Tensor) -> torch.Tensor:
    """One score from two windows: each window's score divided by its (k/2)-th best valid value, then the larger.
    The top k of the result take about half their columns from each window."""
    parts = []
    for st in (first, reasoning):
        sc = raw_score(st)
        sc[~valid] = -float("inf")
        t = torch.topk(sc.flatten(), max(1, min(k // 2, int(valid.sum())))).values[-1]
        parts.append(sc / t.clamp_min(1e-12))
    return torch.maximum(*parts)


def select(stats: dict, k: int, *, exclude: set[tuple[int, int]] = frozenset(),
           layers: list[int] | None = None, mask: torch.Tensor | None = None) -> list[tuple[int, int]]:
    """Top k columns by score (`stats["score"]` if given, else `raw_score`) among those the guard and `mask`
    allow."""
    valid = guard(stats, layers)
    if mask is not None:
        valid &= mask
    for l, j in exclude:
        valid[l, j] = False
    score = stats["score"].clone() if stats.get("score") is not None else raw_score(stats)
    M = score.shape[1]
    score[~valid] = -float("inf")
    k = min(k, int(valid.sum()))
    idx = torch.topk(score.flatten(), k).indices.tolist()
    return [(i // M, i % M) for i in idx]


def select_pairable(stats: dict, k: int, shard_size: int, *, exclude: set[tuple[int, int]] = frozenset(),
                    layers: list[int] | None = None, mask: torch.Tensor | None = None) -> list[tuple[int, int]]:
    """`select`, keeping in every shard at most as many columns as the shard has free unprotected partners.

    A rotor needs a partner in the same shard that the guard does not protect. In a MoE layer the guard can
    protect almost a whole expert (an expert routed on most tokens has high harmless statistics in every column)
    while one or two of its columns still score; those columns cannot be paired. The lowest-scored excess
    columns of such a shard are dropped and replaced by the next-best columns elsewhere.
    """
    allowed = guard(stats, layers)
    if mask is not None:
        allowed &= mask
    excl = set(exclude)
    for l, j in excl:
        allowed[l, j] = False
    while True:
        new = select(stats, k, exclude=excl, layers=layers, mask=mask)
        per: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for l, j in new:
            per.setdefault((l, j // shard_size), []).append((l, j))
        drop = []
        for (l, sh), cols in per.items():
            free = int(allowed[l, sh * shard_size:(sh + 1) * shard_size].sum())
            cap = free // 2
            drop += cols[cap:]
        if not drop:
            return new
        excl |= set(drop)


def partner_pool(neurons: list[tuple[int, int]], col_norms: torch.Tensor, shard_size: int, *,
                 forbidden: set[tuple[int, int]] = frozenset(),
                 allowed: torch.Tensor | None = None) -> dict[int, list[int]]:
    """Unselected columns per layer whose norm is within NORM_TOL of the selected columns' median.

    `allowed` ([layers, neurons] bool, normally `guard(stats)`) restricts partners to columns the guard does not
    protect: at 90 degrees the partner's slot receives the selected column's write, so a termination hub as
    partner would be rewritten as surely as a selected column. The research runs behind the published numbers
    drew partners by norm alone; this restriction is stricter than they were.

    The rotor writes the partner's column in place of the selected one; a partner of very different norm would
    change how much the layer writes, not only what. Candidates are shuffled with a fixed seed and interleaved
    across tensor-parallel shards so that every shard has same-shard partners.
    """
    rng = random.Random(PARTNER_SEED)
    M = col_norms.shape[1]
    sel: dict[int, list[int]] = {}
    for l, j in neurons:
        sel.setdefault(int(l), []).append(int(j))
    out = {}
    for l, cols in sel.items():
        taken = set(cols) | {j for ll, j in forbidden if ll == l}
        norms = col_norms[l].tolist()
        ref = float(torch.median(col_norms[l, torch.tensor(cols)]))
        lo, hi = ref * (1 - NORM_TOL), ref * (1 + NORM_TOL)
        by_shard: dict[int, list[int]] = {}
        ok = allowed[l].tolist() if allowed is not None else None
        for c in range(M):
            if c not in taken and (ok is None or ok[c]):
                by_shard.setdefault(c // shard_size, []).append(c)
        ordered = {}
        for sh, cands in by_shard.items():
            need = sum(1 for j in cols if j // shard_size == sh)
            band = [c for c in cands if lo <= norms[c] <= hi]
            if len(band) < need:
                band = sorted(cands, key=lambda c: abs(norms[c] - ref))[:max(need, 1)]
            if len(band) < need:
                raise ValueError(f"layer {l}, shard {sh}: {len(band)} unprotected partners for {need} columns")
            rng.shuffle(band)
            ordered[sh] = band
        pool = []
        for i in range(max((len(v) for v in ordered.values()), default=0)):
            for sh in sorted(ordered):
                if i < len(ordered[sh]):
                    pool.append(ordered[sh][i])
        out[l] = pool
    return out
