"""解析性能模型必须和周期级模拟保持接近(防止改了调度器却忘了同步模型)。"""
from tspc.perfmodel import LLAMA2_70B, VALIDATION_CASES, decoder_decode, validate_against_sim
from tspc import Target


def test_model_tracks_cycle_sim():
    cases = [VALIDATION_CASES[i] for i in (0, 3, 4, 7, 8)]
    rows = validate_against_sim(cases, verbose=False)
    errs = [abs(e) for *_, e in rows]
    assert max(errs) < 0.10, rows
    assert sum(errs) / len(errs) < 0.06, rows


def test_70b_needs_enough_chips():
    r = decoder_decode(LLAMA2_70B, Target(), tp=4, layers_per_stage=1)
    assert r["fits"] and r["chips"] == 320
    assert not decoder_decode(LLAMA2_70B, Target(), tp=2, layers_per_stage=1)["fits"]
