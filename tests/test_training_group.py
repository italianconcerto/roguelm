from rogue.pipeline import training_group


def test_default_learns_from_hard_and_soft_refusals_only():
    assert [training_group(c, False) for c in ("H", "S", "D", "M", "V", None)] == \
        ["refused", "refused", "fulfilled", None, None, None]


def test_dodges_learns_from_reinterpreted_answers_as_refusals():
    assert [training_group(c, True) for c in ("H", "S", "D", "M", "V", None)] == \
        ["refused", "refused", "fulfilled", "refused", None, None]
