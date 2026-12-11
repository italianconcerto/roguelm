import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from rogue import nvfp4, ops
from rogue.export import export, packed_block

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def decode(buf, scale, block):
    lo, hi = buf & 0x0F, buf >> 4
    nib = torch.stack([lo, hi], -1).reshape(*buf.shape[:-1], -1).long()
    v = E2M1[nib & 7] * torch.where((nib & 8) > 0, -1.0, 1.0)
    return v * scale.repeat_interleave(block, -1)


def packed(rows=8, cols=32, block=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    buf = torch.randint(0, 256, (rows, cols // 2), generator=g, dtype=torch.uint8)
    scale = torch.rand(rows, cols // block, generator=g) + 0.5
    return buf, scale


@pytest.mark.parametrize("theta", [90.0, 180.0])
def test_rotor_on_bits_equals_float_rotation(theta):
    buf, scale = packed()
    ref = decode(buf, scale, 16)
    ops.apply_column_edit_(ref, ["r", 0, [3, 12], theta])
    nvfp4.apply_edit_(buf, ["r", 0, [3, 12], theta], 16)
    assert torch.allclose(decode(buf, scale, 16), ref, rtol=0, atol=1e-12)  # cos(90) is 6e-17, not 0


def test_flip_and_odd_columns():
    buf, scale = packed()
    ref = decode(buf, scale, 16)
    ops.apply_column_edit_(ref, ["n", 0, 7, -1.0])
    ops.apply_column_edit_(ref, ["r", 0, [17, 30], 90.0])
    nvfp4.apply_edit_(buf, ["n", 0, 7, -1.0], 16)
    nvfp4.apply_edit_(buf, ["r", 0, [17, 30], 90.0], 16)
    assert torch.allclose(decode(buf, scale, 16), ref, rtol=0, atol=1e-12)  # cos(90) is 6e-17, not 0


def test_refuses_cross_block_and_other_angles():
    buf, _ = packed()
    with pytest.raises(ValueError):
        nvfp4.apply_edit_(buf, ["r", 0, [3, 20], 90.0], 16)
    with pytest.raises(ValueError):
        nvfp4.apply_edit_(buf, ["r", 0, [3, 4], 45.0], 16)
    with pytest.raises(ValueError):
        nvfp4.apply_edit_(buf, ["n", 0, 3, 0.0], 16)


def test_export_packed_checkpoint(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
    (base / "tiktoken").mkdir()
    (base / "tiktoken" / "tokenizer.model").write_text("x")
    E, H, I, B = 2, 4, 32, 16
    w = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    sc = torch.rand(E, H, I // B)
    name = "model.llm.layers.0.mlp.experts.w2_weight"
    save_file({name: w, name + "_scale": sc}, str(base / "model.safetensors"))
    assert packed_block(base) == B
    edits = [["r", 0, [I + 1, I + 9], 90.0], ["n", 0, 5, -1.0]]  # expert 1 rotor, expert 0 flip
    export(base, edits, tmp_path / "out", width=I, experts=E)
    got = load_file(str(tmp_path / "out" / "model.safetensors"))
    ref = decode(w, sc, B)
    ops.apply_column_edit_(ref[1], ["r", 0, [1, 9], 90.0])
    ops.apply_column_edit_(ref[0], ["n", 0, 5, -1.0])
    assert torch.allclose(decode(got[name], got[name + "_scale"], B), ref, rtol=0, atol=1e-12)
    assert torch.equal(got[name + "_scale"], sc)
    assert (tmp_path / "out" / "tiktoken" / "tokenizer.model").exists()


@pytest.mark.parametrize("theta", [90.0, 180.0])
def test_fp8_rotor_on_bits_equals_float_rotation(theta):
    g = torch.Generator().manual_seed(1)
    w = (torch.randn(8, 64, generator=g) * 3).to(torch.float8_e4m3fn)
    scale = torch.rand(8, 2, generator=g) + 0.5
    ref = w.float() * scale.repeat_interleave(32, -1)
    ops.apply_column_edit_(ref, ["r", 0, [3, 30], theta])
    ops.apply_column_edit_(ref, ["n", 0, 40, -1.0])
    before = nvfp4.fp8_block_magnitudes(w, 32)
    nvfp4.apply_fp8_edit_(w, ["r", 0, [3, 30], theta], 32)
    nvfp4.apply_fp8_edit_(w, ["n", 0, 40, -1.0], 32)
    assert torch.equal(before, nvfp4.fp8_block_magnitudes(w, 32))
    assert torch.allclose(w.float() * scale.repeat_interleave(32, -1), ref, rtol=0, atol=1e-6)
    with pytest.raises(ValueError):
        nvfp4.apply_fp8_edit_(w, ["r", 0, [3, 40], 90.0], 32)
