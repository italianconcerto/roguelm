from rogue.pipeline import adaptive_step


def test_fast_progress_keeps_step():
    assert adaptive_step([0.50, 0.11, 0.06], 0.08, 4) == 1


def test_stall_doubles_up_to_cap():
    # Qwen4 with k_frac 0.0009: 26.0 -> 21.9 -> 22.4 -> 18.5 -> 13.9
    assert adaptive_step([0.272, 0.260], 0.08, 4) == 2
    assert adaptive_step([0.272, 0.260, 0.219, 0.224, 0.185], 0.08, 4) == 4


def test_no_history():
    assert adaptive_step([], 0.08, 4) == 1 and adaptive_step([0.9], 0.08, 4) == 1
