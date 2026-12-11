"""Column edits on NVFP4-packed expert down projections, exact on the stored bits.

An NVFP4 tensor stores two e2m1 values per byte along the last (input) axis and one scale per block of `block`
consecutive values of a row. A 90 degree rotor maps (w_i, w_j) to (-w_j, w_i): when i and j sit in the same block,
both values keep their block scale, so the rotation is a swap of two nibbles and a sign flip (bit 3 of the
nibble). No requantization, and the dequantized result equals the bf16 rotation of the dequantized weights bit for
bit. A 180 degree rotor or a sign flip only flips sign bits. Other angles are refused.

Block-scaled FP8 (e4m3 values, one scale per block, as in Inkling 2's last layers) works the same way with one
value per byte and the sign in bit 7: see `apply_fp8_edit_`.
"""
from __future__ import annotations

import torch

SIGN = 0x08


def _nibble(buf: torch.Tensor, c: int, low_first: bool = True) -> torch.Tensor:
    b = buf[..., c // 2]
    return (b & 0x0F) if (c % 2 == 0) == low_first else (b >> 4)


def _set_nibble_(buf: torch.Tensor, c: int, v: torch.Tensor, low_first: bool = True) -> None:
    b = buf[..., c // 2]
    if (c % 2 == 0) == low_first:
        buf[..., c // 2] = (b & 0xF0) | (v & 0x0F)
    else:
        buf[..., c // 2] = (b & 0x0F) | ((v & 0x0F) << 4)


def apply_edit_(buf: torch.Tensor, edit: list, block: int, low_first: bool = True) -> None:
    """Apply one edit in place to a packed matrix `buf` of shape [rows, columns / 2] (uint8)."""
    if buf.dtype != torch.uint8:
        raise TypeError(f"packed NVFP4 expected, got {buf.dtype}")
    kind, _, idx, param = edit
    if kind == "n":
        if param != -1.0:
            raise ValueError("on NVFP4 weights only the sign flip (-1) is exact")
        _set_nibble_(buf, idx, _nibble(buf, idx, low_first) ^ SIGN, low_first)
        return
    i, j = idx
    if i // block != j // block:
        raise ValueError(f"rotor ({i}, {j}) crosses an NVFP4 block of {block}: it would need requantization")
    a, b = _nibble(buf, i, low_first).clone(), _nibble(buf, j, low_first).clone()
    if param == 90.0:
        _set_nibble_(buf, i, b ^ SIGN, low_first)
        _set_nibble_(buf, j, a, low_first)
    elif param == 180.0:
        _set_nibble_(buf, i, a ^ SIGN, low_first)
        _set_nibble_(buf, j, b ^ SIGN, low_first)
    else:
        raise ValueError(f"rotor angle {param} is not exact on NVFP4 weights (90 or 180 only)")


def block_magnitudes(buf: torch.Tensor, block: int, low_first: bool = True) -> torch.Tensor:
    """Sorted magnitude codes of every (row, block): invariant under same-block swaps and sign flips."""
    lo, hi = buf & 0x0F, buf >> 4
    nib = torch.stack([lo, hi] if low_first else [hi, lo], dim=-1).reshape(*buf.shape[:-1], -1)
    mag = (nib & 0x07).reshape(*buf.shape[:-1], -1, block)
    return mag.sort(dim=-1).values


FP8_SIGN = 0x80


def apply_fp8_edit_(buf: torch.Tensor, edit: list, block: int) -> None:
    """Apply one edit in place to a block-scaled FP8 matrix `buf` [rows, columns] (float8_e4m3fn), on its bits."""
    if buf.dtype != torch.float8_e4m3fn:
        raise TypeError(f"float8_e4m3fn expected, got {buf.dtype}")
    u = buf.view(torch.uint8)
    kind, _, idx, param = edit
    if kind == "n":
        if param != -1.0:
            raise ValueError("on FP8 weights only the sign flip (-1) is exact")
        u[..., idx] ^= FP8_SIGN
        return
    i, j = idx
    if i // block != j // block:
        raise ValueError(f"rotor ({i}, {j}) crosses an FP8 scale block of {block}: it would need requantization")
    a, b = u[..., i].clone(), u[..., j].clone()
    if param == 90.0:
        u[..., i] = b ^ FP8_SIGN
        u[..., j] = a
    elif param == 180.0:
        u[..., i] = a ^ FP8_SIGN
        u[..., j] = b ^ FP8_SIGN
    else:
        raise ValueError(f"rotor angle {param} is not exact on FP8 weights (90 or 180 only)")


def fp8_block_magnitudes(buf: torch.Tensor, block: int) -> torch.Tensor:
    """Sorted magnitude bits of every (row, block) of an FP8 matrix: invariant under same-block swaps and sign flips."""
    u = buf.view(torch.uint8) & 0x7F
    return u.reshape(*u.shape[:-1], -1, block).sort(dim=-1).values
