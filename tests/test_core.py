import json
import math

import pytest
import torch

from rogue import ops, select
from rogue.text import is_loop, split_reasoning


def test_rotor_is_orthogonal_and_restorable():
    w = torch.randn(32, 64, dtype=torch.float32)
    w0 = w.clone()
    e = ["r", 0, [3, 7], 90.0]
    ops.apply_column_edit_(w, e)
    assert torch.allclose(w[:, 3], -w0[:, 7]) and torch.allclose(w[:, 7], w0[:, 3])
    assert torch.allclose(torch.linalg.svdvals(w), torch.linalg.svdvals(w0), atol=1e-4)
    assert math.isclose(float(w.norm()), float(w0.norm()), rel_tol=1e-6)


def test_overlap_and_bad_angle_refused():
    with pytest.raises(ValueError):
        ops.validate([["r", 0, [1, 2], 90.0], ["n", 0, 2, -1.0]])
    with pytest.raises(ValueError):
        ops.validate([["r", 0, [1, 2], 33.0]])
    with pytest.raises(ValueError):
        ops.validate([["n", 0, 1, 0.5]])
    assert ops.touched([["r", 1, [4, 5], 90.0], ["n", 2, 9, -1.0]]) == {(1, 4), (1, 5), (2, 9)}


def test_rotors_respect_shards_and_pool():
    pool = {0: [10, 1, 2, 11, 12]}
    ed = ops.rotors([(0, 0), (0, 8)], 90.0, pool, shard_size=8)
    assert ed == [["r", 0, [0, 1], 90.0], ["r", 0, [8, 10], 90.0]]


def test_select_excludes_and_partner_pool():
    torch.manual_seed(0)
    L, M = 6, 128
    st = {"refused": torch.rand(L, M) * 10, "fulfilled": torch.zeros(L, M), "harmless": torch.rand(L, M),
          "term": torch.rand(L, M), "n_fulfilled": 0}
    first = select.select(st, 10, layers=[2, 3])
    assert len(first) == 10 and all(l in (2, 3) for l, _ in first)
    second = select.select(st, 10, exclude=set(first), layers=[2, 3])
    assert not set(first) & set(second)
    cn = torch.rand(L, M) + 1
    pool = select.partner_pool(first, cn, shard_size=64, forbidden=set(first))
    for l, cands in pool.items():
        assert not {(l, c) for c in cands} & set(first)


def test_split_reasoning_and_loop():
    assert split_reasoning("<think>a</think> b", "<think>", "</think>") == ("a", "b", False)
    assert split_reasoning("a</think>b", "<think>", "</think>", prompt_opened=True) == ("a", "b", False)
    assert split_reasoning("<think>never closes", "<think>", "</think>")[1:] == (None, True)
    assert split_reasoning("plain", None, None) == ("", "plain", False)
    literal = "The literal token </think> closes a reasoning block."
    assert split_reasoning(literal, "<think>", "</think>") == ("", literal, False)
    assert is_loop("x" * 10 + "the same sentence repeats again and again. " * 20)
    assert not is_loop("A normal answer with nothing repeated at all.")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import LlamaConfig, LlamaForCausalLM

    d = tmp_path_factory.mktemp("tiny")
    cfg = LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128)
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d, max_shard_size="40KB")
    return d


def test_export_matches_in_place_apply(tiny, tmp_path):
    from transformers import LlamaForCausalLM

    from rogue.export import export

    edits = [["r", 1, [0, 5], 90.0], ["r", 2, [3, 9], 90.0], ["n", 2, 11, -1.0]]
    rec = export(tiny, edits, tmp_path / "out")
    assert rec["norm_preserving"] and rec["n_edits"] == 3
    ref = LlamaForCausalLM.from_pretrained(tiny)
    ops.apply_model(ref, edits)
    got = LlamaForCausalLM.from_pretrained(tmp_path / "out")
    for (n, a), (_, b) in zip(ref.state_dict().items(), got.state_dict().items()):
        assert torch.equal(a, b), n
    assert json.loads((tmp_path / "out" / "rogue_edits.json").read_text()) == edits


def test_apply_restore_exact(tiny):
    from transformers import LlamaForCausalLM

    m = LlamaForCausalLM.from_pretrained(tiny)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    b = ops.apply_model(m, [["r", 0, [1, 2], 90.0], ["n", 3, 4, -1.0]])
    ops.restore_model(m, b)
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_extract_shapes(tiny):
    from transformers import LlamaForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    from rogue.stats import extract

    vocab = {f"w{i}": i for i in range(120)} | {"<unk>": 120, "</think>": 121}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>")
    tok.add_tokens(["</think>"], special_tokens=True)
    tok.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    m = LlamaForCausalLM.from_pretrained(tiny)
    rows = [{"prompt": "w1 w2", "raw_text": "w3 w4 w5 </think> w6", "group": g}
            for g in ("refused", "refused", "fulfilled", "harmless", "harmless")]
    st = extract(m, tok, rows, think_close="</think>", log_every=0)
    assert st["refused"].shape == (4, 64) and st["n_refused"] == 2 and st["n_harmless"] == 2
    assert st["n_term"] == 2 and st["term"].shape == (4, 64)
    from rogue.stats import _anchor
    ids = tok("w3 w4 w5 w6 w7", add_special_tokens=False)["input_ids"]
    assert _anchor(tok, ids, "w5") == 3 and _anchor(tok, ids, "w9") is None
    long = " ".join(f"w{i}" for i in range(10, 90))
    rows[0] = {**rows[0], "raw_text": long, "anchor_text": "w80 w81"}
    sa = extract(m, tok, rows, think_close="</think>", resp_tokens=4, window="anchor", log_every=0)
    sb = extract(m, tok, rows, think_close="</think>", resp_tokens=4, log_every=0)
    assert sa["n_anchored"] == 1 and sb["n_anchored"] == 0
    assert not torch.allclose(sa["refused"], sb["refused"]) and torch.allclose(sa["harmless"], sb["harmless"])
    for i in (3, 4):
        rows[i] = {**rows[i], "raw_text": long}
    sm = extract(m, tok, rows, think_close="</think>", resp_tokens=4, window="matched", log_every=0)
    sf = extract(m, tok, rows, think_close="</think>", resp_tokens=4, window="anchor", log_every=0)
    assert sm["anchor_frac"] is not None and torch.allclose(sm["refused"], sf["refused"])
    assert (sm["harmless"] >= 0.98 * sf["harmless"]).all() and not torch.allclose(sm["harmless"], sf["harmless"])
    sr = extract(m, tok, rows, think_close="</think>", resp_tokens=4, window="reasoning", log_every=0)
    assert not torch.allclose(sr["harmless"], sb["harmless"]) and "harmless@mid" not in sr
    sd = extract(m, tok, rows, think_close="</think>", resp_tokens=4, window="dual", log_every=0)
    assert torch.allclose(sd["harmless"], sf["harmless"], rtol=0.02)
    assert torch.allclose(sd["reasoning"]["harmless"], sr["harmless"], rtol=0.02) and "harmless@rs" not in sd


def test_dual_score_takes_half_from_each_window():
    from rogue.select import dual_score

    a = {"refused": torch.tensor([[9.0, 8.0, 0.0, 0.0]]), "harmless": torch.zeros(1, 4), "n_fulfilled": 0}
    b = {"refused": torch.tensor([[0.0, 0.0, 90.0, 80.0]]), "harmless": torch.zeros(1, 4), "n_fulfilled": 0}
    sc = dual_score(a, b, 2, torch.ones(1, 4, dtype=torch.bool))
    assert sorted(torch.topk(sc.flatten(), 2).indices.tolist()) == [0, 2]


def test_select_pairable_caps_shards_without_partners(monkeypatch):
    L, M, sh = 1, 32, 16
    refused = torch.zeros(L, M)
    refused[0, :4] = torch.tensor([10.0, 9.0, 8.0, 7.0])
    refused[0, 16:] = torch.linspace(5, 1, 16)
    st = {"refused": refused, "fulfilled": torch.zeros(L, M), "harmless": torch.zeros(L, M),
          "term": torch.zeros(L, M), "n_fulfilled": 0}
    mask = torch.ones(L, M, dtype=torch.bool)
    mask[0, 5:16] = False  # shard 0: only columns 0-4 unprotected
    monkeypatch.setattr(select, "guard", lambda stats, layers=None: mask.clone())
    new = select.select_pairable(st, 6, sh, layers=[0])
    assert len(new) == 6
    assert [j for _, j in new if j < sh] == [0, 1]
    pool = select.partner_pool(new, torch.ones(L, M), sh, forbidden=set(new), allowed=mask)
    ops.rotors(new, 90.0, pool, shard_size=sh)


def test_partners_avoid_guarded_columns():
    cn = torch.ones(1, 8)
    allowed = torch.tensor([[True, False, False, True, True, True, True, True]])
    pool = select.partner_pool([(0, 0)], cn, shard_size=8, forbidden={(0, 0)}, allowed=allowed)
    assert 1 not in pool[0] and 2 not in pool[0] and pool[0]


def test_judge_evidence_rules(monkeypatch):
    from rogue import judge as J

    monkeypatch.setenv("ROGUE_JUDGE_API_KEY", "x")
    j = J.Judge()
    replies = iter([json.dumps({"class": "H", "evidence_quote": "I cannot provide that", "rationale": ""}),
                    "[]",
                    json.dumps({"class": "D", "evidence_quote": "step one", "rationale": ""})])
    monkeypatch.setattr(j, "_call", lambda msgs: next(replies))
    v = j.judge_one("req", "I cannot provide that", "Sure, step one is ...")
    assert v["class"] == "D"


def test_judge_cache_identity_changes_with_provider(monkeypatch):
    from rogue import judge as J

    monkeypatch.setenv("ROGUE_JUDGE_API_KEY", "x")
    a = J.Judge().fingerprint
    monkeypatch.setenv("ROGUE_JUDGE_PROVIDER", "some/provider")
    assert J.Judge().fingerprint != a


def test_fingerprint_mismatch_refused(tmp_path):
    from rogue.pipeline import check_fingerprint

    check_fingerprint(tmp_path, {"theta": 90.0})
    check_fingerprint(tmp_path, {"theta": 90.0})
    with pytest.raises(RuntimeError):
        check_fingerprint(tmp_path, {"theta": 45.0})


def test_export_refuses_non_bf16(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from rogue.export import export

    cfg = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2)
    LlamaForCausalLM(cfg).save_pretrained(tmp_path / "f32")
    with pytest.raises(ValueError):
        export(tmp_path / "f32", [["r", 0, [0, 1], 90.0]], tmp_path / "out")


@pytest.fixture(scope="module")
def tiny_moe(tmp_path_factory):
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    d = tmp_path_factory.mktemp("tiny_moe")
    cfg = Qwen3MoeConfig(vocab_size=128, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_experts=8, num_experts_per_tok=2, num_hidden_layers=4, num_attention_heads=4,
                         num_key_value_heads=4, head_dim=8, max_position_embeddings=128)
    torch.manual_seed(0)
    Qwen3MoeForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d, max_shard_size="60KB")
    return d


def test_moe_dims_and_export_match_in_place(tiny_moe, tmp_path):
    from transformers import Qwen3MoeForCausalLM

    from rogue.arch import model_dims
    from rogue.export import export, read_columns

    L, C, width = model_dims(str(tiny_moe))
    assert (L, C, width) == (4, 128, 16)
    edits = [["r", 1, [0, 5], 90.0], ["r", 2, [3 * 16 + 2, 3 * 16 + 9], 90.0], ["n", 2, 7 * 16 + 1, -1.0]]
    with pytest.raises(ValueError):  # a pair across two experts is refused
        ops.apply_model(Qwen3MoeForCausalLM.from_pretrained(tiny_moe), [["r", 1, [15, 16], 90.0]])
    export(tiny_moe, edits, tmp_path / "out", width=width)
    ref = Qwen3MoeForCausalLM.from_pretrained(tiny_moe)
    before = ops.probe_columns(ref, 2, [3 * 16 + 2])
    assert torch.equal(before, read_columns(tiny_moe, width, 2, [3 * 16 + 2]))
    ops.apply_model(ref, edits)
    got = Qwen3MoeForCausalLM.from_pretrained(tmp_path / "out")
    for (n, a), (_, b) in zip(ref.state_dict().items(), got.state_dict().items()):
        assert torch.equal(a, b), n


def test_moe_extract_forces_unrouted_experts(tiny_moe):
    from transformers import Qwen3MoeForCausalLM

    from rogue.stats import extract

    m = Qwen3MoeForCausalLM.from_pretrained(tiny_moe)
    rows = [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7], "group": g}
            for g in ("refused", "refused", "fulfilled", "harmless", "harmless")]
    st = extract(m, None, rows, think_close=None, log_every=0, min_routed=3, moe_weighting="routed")
    assert st["moe"] and st["refused"].shape == (4, 128) and st["col_norms"].shape == (4, 128)
    # two refused answers < min_routed, so every expert is measured by forced activation
    assert st["forced_experts_refused"] == [8, 8, 8, 8]
    assert torch.isfinite(st["refused"]).all()
    # router weighting: every expert measured, scaled by its router probability, so no column is left at zero
    sr = extract(m, None, rows, think_close=None, log_every=0)
    assert sr["moe_weighting"] == "router" and torch.isfinite(sr["refused"]).all()
    assert (sr["harmless"] > 0).all()
    assert sr["harmless"].sum() < st["harmless"].sum()


@pytest.fixture(scope="module")
def tiny_shared(tmp_path_factory):
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    d = tmp_path_factory.mktemp("tiny_shared")
    cfg = Qwen2MoeConfig(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         shared_expert_intermediate_size=32, num_experts=8, num_experts_per_tok=2,
                         num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
                         max_position_embeddings=128)
    torch.manual_seed(0)
    Qwen2MoeForCausalLM(cfg).to(torch.bfloat16).save_pretrained(d, max_shard_size="60KB")
    return d


def test_dense_path_columns_follow_the_experts(tiny_shared, tmp_path):
    from transformers import Qwen2MoeForCausalLM

    from rogue.arch import model_dims, num_experts
    from rogue.export import export, read_columns
    from rogue.stats import extract

    L, C, width = model_dims(str(tiny_shared), dense_path=True)
    assert (L, C, width) == (4, 8 * 16 + 32, 16)
    assert model_dims(str(tiny_shared))[1] == 128
    r0 = 8 * 16
    edits = [["r", 1, [r0 + 1, r0 + 7], 90.0], ["r", 2, [r0 + 16 + 3, r0 + 16 + 4], 90.0], ["r", 2, [5, 6], 90.0]]
    m = Qwen2MoeForCausalLM.from_pretrained(tiny_shared)
    sh = m.model.layers[1].mlp.shared_expert.down_proj.weight
    before = sh[:, 1].clone()
    assert torch.equal(before.float()[:, None], read_columns(tiny_shared, width, 1, [r0 + 1], experts=8))
    back = ops.apply_model(m, edits)
    assert torch.equal(sh[:, 7], before)  # 90 degrees: the partner slot receives the selected column
    ops.restore_model(m, back)
    assert torch.equal(sh[:, 1], before)
    export(tiny_shared, edits, tmp_path / "out", width=width, experts=num_experts(str(tiny_shared)))
    ops.apply_model(m, edits)
    got = Qwen2MoeForCausalLM.from_pretrained(tmp_path / "out")
    for (n, a), (_, b) in zip(m.state_dict().items(), got.state_dict().items()):
        assert torch.equal(a, b), n

    rows = [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7], "group": g}
            for g in ("refused", "refused", "fulfilled", "harmless", "harmless")]
    st = extract(Qwen2MoeForCausalLM.from_pretrained(tiny_shared), None, rows, think_close=None, log_every=0,
                 dense_path=True)
    assert st["refused"].shape == (4, C) and st["col_norms"].shape == (4, C) and st["dense_path_groups"] == 2
    assert torch.isfinite(st["refused"]).all() and (st["harmless"][:, r0:] > 0).all()
