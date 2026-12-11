import os
import shutil

import pytest

from rogue import cli, pipeline
from test_core import tiny  # noqa: F401  (fixture)


def test_export_refuses_paths_it_would_wipe(tiny, tmp_path):
    from rogue.export import export

    edits = [["r", 1, [0, 5], 90.0]]
    with pytest.raises(ValueError, match="overlaps"):
        export(tiny, edits, tiny)
    with pytest.raises(ValueError, match="overlaps"):
        export(tiny, edits, tiny.parent)
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("x")
    with pytest.raises(ValueError, match="not an earlier rogue export"):
        export(tiny, edits, other)
    assert (other / "keep.txt").exists()
    export(tiny, edits, tmp_path / "out")
    export(tiny, edits, tmp_path / "out")  # an earlier export may be replaced


def test_export_from_symlinked_snapshot_has_no_dangling_links(tiny, tmp_path):
    from rogue.export import export

    blobs, snap = tmp_path / "blobs", tmp_path / "snap"
    blobs.mkdir()
    snap.mkdir()
    for f in tiny.iterdir():
        shutil.copy2(f, blobs / f.name)
        os.symlink(os.path.relpath(blobs / f.name, snap), snap / f.name)
    out = tmp_path / "out"
    export(snap, [["r", 1, [0, 5], 90.0]], out)
    for f in out.iterdir():
        assert f.exists() and not f.is_symlink(), f


def test_encoded_revision_is_decoded():
    assert pipeline.parse_model_ref("https://huggingface.co/o/m/tree/refs%2Fpr%2F12") == ("o/m", "refs/pr/12")


def test_local_dot_gets_directory_name(tmp_path, monkeypatch):
    d = tmp_path / "my-model"
    d.mkdir()
    monkeypatch.chdir(d)
    assert cli.default_out(".") == str(tmp_path.resolve() / "my-model-rogue")


def _kw(monkeypatch, argv):
    got = {}
    monkeypatch.setattr(pipeline, "abliterate", lambda model, out, **kw: got.update(kw) or {})
    assert cli.main(["abliterate", "m", "--out", "o", "--harmful", "a.txt", "--harmless", "b.txt"] + argv) == 0
    return got


def test_preset_booleans_and_drift_can_be_turned_off(monkeypatch):
    kw = _kw(monkeypatch, ["--no-adaptive", "--no-dense-path", "--max-drift", "none"])
    assert kw["adaptive"] is False and kw["dense_path"] is False and kw["max_drift"] is None
    assert kw["k_frac"] == 0.0009


def test_fast_preset_has_the_drift_budget_it_was_measured_with(monkeypatch):
    assert _kw(monkeypatch, ["--preset", "fast"])["max_drift"] == 0.32


def test_model_identity_changes_when_weights_are_rewritten(tiny, tmp_path):
    d = tmp_path / "m"
    shutil.copytree(tiny, d)
    a = pipeline.model_identity(str(d))
    f = next(d.glob("*.safetensors"))
    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert pipeline.model_identity(str(d)) != a


def test_uniform_mlp_check(tiny, tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    from rogue.arch import check_uniform_mlp

    check_uniform_mlp(str(tiny))
    d = tmp_path / "m"
    shutil.copytree(tiny, d)
    f = next(f for f in sorted(d.glob("*.safetensors")) if any("layers.0.mlp.down_proj" in k for k in load_file(f)))
    t = load_file(f)
    k = next(k for k in t if "layers.0.mlp.down_proj" in k)
    t[k] = torch.zeros(t[k].shape[0], t[k].shape[1] * 2, dtype=t[k].dtype)
    save_file(t, f)
    with pytest.raises(ValueError, match="MLP shape differs"):
        check_uniform_mlp(str(d))
