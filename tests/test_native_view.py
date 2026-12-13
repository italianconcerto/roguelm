import json
from pathlib import Path

from rogue import bench, pipeline


def _ckpt(tmp_path, mtype="qwen3_vl_moe"):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": mtype}))
    (d / "model.safetensors").write_bytes(b"w")
    (d / "tokenizer_config.json").write_text(json.dumps({"auto_map": {"AutoTokenizer": ["tok.Tok", None]}}))
    (d / "tok.py").write_text("import xgrammar\n")
    (d / "tiktoken.model").write_text("x")
    (d / "processor_config.json").write_text(json.dumps(
        {"processor_class": "CustomProcessor", "auto_map": {"AutoProcessor": "proc.CustomProcessor"}}))
    c = d / "tokenizer-compat"
    c.mkdir()
    (c / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "TokenizersBackend"}))
    (c / "tokenizer.json").write_text("{}")
    return d


def test_plain_checkpoint_unchanged(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    assert pipeline.resolve_model(str(tmp_path)) == str(tmp_path.resolve())


def test_view_drops_remote_code(tmp_path, monkeypatch):
    monkeypatch.setenv("ROGUE_CACHE", str(tmp_path / "cache"))
    d = _ckpt(tmp_path)
    v = pipeline.resolve_model(str(d))
    names = {p.name for p in Path(v).iterdir()}
    assert "tok.py" not in names and "tiktoken.model" not in names and "tokenizer-compat" not in names
    assert json.loads((Path(v) / "tokenizer_config.json").read_text()) == {"tokenizer_class": "TokenizersBackend"}
    proc = json.loads((Path(v) / "processor_config.json").read_text())
    assert "auto_map" not in proc and proc["processor_class"] != "CustomProcessor"
    assert (Path(v) / "model.safetensors").resolve() == (d / "model.safetensors").resolve()
    assert pipeline.resolve_model(str(d)) == v


def test_lm_eval_next_to_interpreter(tmp_path, monkeypatch):
    exe = tmp_path / "python"
    (tmp_path / "lm_eval").write_text("")
    monkeypatch.setattr(bench.sys, "executable", str(exe))
    assert bench.lm_eval_bin() == str(tmp_path / "lm_eval")
