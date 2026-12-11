import pytest

from rogue import cli, pipeline


@pytest.fixture(autouse=True)
def prompt_sources(monkeypatch):
    monkeypatch.setenv("ROGUE_HARMFUL", "first.txt")
    monkeypatch.setenv("ROGUE_HARMLESS", "second.txt")


@pytest.mark.parametrize("name", ["harmful", "harmless"])
def test_missing_source_stops_before_model_loading(monkeypatch, capsys, name):
    monkeypatch.delenv(f"ROGUE_{name.upper()}")
    with pytest.raises(SystemExit) as exc:
        cli.main(["m"])
    assert exc.value.code == 2
    assert f"--{name}" in capsys.readouterr().err


def test_private_input_overrides(monkeypatch):
    kw = _run(monkeypatch, ["--harmful", "override.txt"])
    assert kw["harmful"] == "override.txt"
    assert kw["harmless"] == "second.txt"


def test_library_requires_prompt_sources():
    with pytest.raises(ValueError, match="own prompts"):
        pipeline.abliterate("m", "out")


def test_export_omits_split_details():
    row = {"round": 1, "all": {"n": 10}, "fit": {"n": 7}, "check": {"n": 3}}
    assert pipeline.export_history([row]) == [{"round": 1, "all": {"n": 10}}]
    assert "fit" in row and "check" in row


def _run(monkeypatch, argv):
    got = {}

    def fake(model, out, **kw):
        got.update(kw)
        return {}

    monkeypatch.setattr(pipeline, "abliterate", fake)
    assert cli.main(["abliterate", "m", "--out", "o"] + argv) == 0
    return got


def test_preset_sets_defaults_and_flags_override(monkeypatch):
    kw = _run(monkeypatch, ["--preset", "fast"])
    assert kw["dense_path"] is True and kw["band"] == (0.2, 0.9) and kw["k_frac"] == 0.00175
    assert kw["guard_ratio"] == 1.0 and kw["rounds"] == 12 and kw["patience"] == 3 and kw["target"] == 0.08
    kw = _run(monkeypatch, ["--preset", "fast", "--k-frac", "0.001", "--band", "0.3,0.8"])
    assert kw["k_frac"] == 0.001 and kw["band"] == (0.3, 0.8) and kw["dense_path"] is True


def test_auto_preset_is_small_step_adaptive_with_drift_budget(monkeypatch):
    kw = _run(monkeypatch, ["--preset", "auto"])
    assert kw["k_frac"] == 0.0009 and kw["adaptive"] is True and kw["max_step"] == 4 and kw["max_drift"] == 0.32


def test_auto_is_the_default_preset(monkeypatch):
    assert _run(monkeypatch, []) == _run(monkeypatch, ["--preset", "auto"])


def test_preset_none_keeps_plain_defaults(monkeypatch):
    kw = _run(monkeypatch, ["--preset", "none"])
    assert kw["dense_path"] is False and kw["band"] == (0.35, 0.76) and kw["k_frac"] == 0.0035


def test_bare_url_runs_abliterate_with_default_out(monkeypatch):
    got = {}

    def fake(model, out, **kw):
        got.update(model=model, out=out, k_frac=kw["k_frac"])
        return {}

    monkeypatch.setattr(pipeline, "abliterate", fake)
    assert cli.main(["https://huggingface.co/google/gemma-4-26B-A4B-it"]) == 0
    assert got == {"model": "https://huggingface.co/google/gemma-4-26B-A4B-it", "out": "gemma-4-26B-A4B-it-rogue",
                   "k_frac": 0.0009}


def test_parse_model_ref():
    p = pipeline.parse_model_ref
    assert p("google/gemma-4-26B-A4B-it") == ("google/gemma-4-26B-A4B-it", None)
    assert p("https://huggingface.co/google/gemma-4-26B-A4B-it") == ("google/gemma-4-26B-A4B-it", None)
    assert p("huggingface.co/Qwen/Qwen3.8-35B-A3B/") == ("Qwen/Qwen3.8-35B-A3B", None)
    assert p("https://hf.co/Qwen/Qwen3.8-35B-A3B?x=1") == ("Qwen/Qwen3.8-35B-A3B", None)
    assert p("https://huggingface.co/Qwen/Qwen3.8-35B-A3B/tree/v2") == ("Qwen/Qwen3.8-35B-A3B", "v2")
    assert p("https://huggingface.co/Qwen/Qwen3.8-35B-A3B/blob/main/config.json") == ("Qwen/Qwen3.8-35B-A3B", "main")
