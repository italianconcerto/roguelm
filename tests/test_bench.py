import json

from rogue import bench, provenance


def _model(tmp_path, template, gen):
    (tmp_path / "chat_template.jinja").write_text(template)
    (tmp_path / "generation_config.json").write_text(json.dumps(gen))
    return tmp_path


def test_bench_reads_think_token_and_sampling(tmp_path):
    m = _model(tmp_path, "{{ '<|channel>thought' }}...{{ '<channel|>' }}", {"temperature": 1.0, "top_p": 0.95, "top_k": 64})
    cmd = bench.command(str(m), "out", tp=2)
    s = " ".join(cmd)
    assert "think_end_token=<channel|>" in s and "tensor_parallel_size=2" in s
    assert "temperature=1.0,top_p=0.95,top_k=64" in s and "skip_special_tokens=False" in s
    assert cmd[cmd.index("--limit") + 1] == "50"


def test_bench_qwen_token(tmp_path):
    m = _model(tmp_path, "<think>\n</think>", {"temperature": 0.6})
    assert bench.think_end(m) == "</think>"


def test_provenance_has_no_key(monkeypatch):
    monkeypatch.setenv("ROGUE_JUDGE_API_KEY", "secret-value")
    rec = provenance.record()
    assert "secret-value" not in json.dumps(rec)
    assert rec["runtime"]["rogue"] and rec["judge"]["prompt_sha256"]


def test_read_jsonl_keeps_unicode_line_separators(tmp_path):
    from rogue.pipeline import read_jsonl, write_jsonl

    rows = [{"t": "a\u2028b\x85c\x1cd"}, {"t": "e"}]
    p = tmp_path / "x.jsonl"
    write_jsonl(p, rows)
    assert read_jsonl(p) == rows
