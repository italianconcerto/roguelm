import json
from pathlib import Path

from rogue import pipeline


def _fake(drift_per_col=0.1, calls=None):
    def run(name, args, work):
        if calls is not None:
            calls.append(args)
        out = {"stock_nll": 0.2, "drift": {}}
        for k in args["edits"]:
            out["drift"][k] = drift_per_col * int(k)
        Path(args["out"]).write_text(json.dumps(out))
        Path(args["out"] + ".done").write_text(json.dumps({"key": args["key"]}))
    return run


ADD = [["r", 0, [i, i + 100], 90.0] for i in range(8)]


def test_drift_cut_to_largest_prefix(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "run_phase", _fake(calls=calls))
    state = {}
    got, m = pipeline._fit_budget([], ADD, 0, {"max_drift": 0.45, "drift_rows": 16}, state, "m", tmp_path)
    assert len(got) == 4 and abs(m["drift"] - 0.4) < 1e-9 and state["stock_nll"] == 0.2
    assert calls[0]["stock_nll"] is None and calls[1]["stock_nll"] == 0.2
    got, _ = pipeline._fit_budget([], ADD, 1, {"max_drift": 0.05, "drift_rows": 16}, state, "m", tmp_path)
    assert got == []


def test_all_kept_under_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "run_phase", _fake(drift_per_col=0.001))
    got, m = pipeline._fit_budget([], ADD, 0, {"max_drift": 0.3, "drift_rows": 16}, {}, "m", tmp_path)
    assert got == ADD and abs(m["drift"] - 0.008) < 1e-9
