"""投机解码在模拟芯片上的端到端测试:输出必须与目标模型自己逐 token 贪心解码完全相同。"""
from tspc.models import LMConfig, lm_weights
from tspc.specrun import LM, ToyModel, greedy, spec_chain, spec_tree

CFG = LMConfig(n_layers=3)
MODEL = ToyModel(CFG, lm_weights(CFG, seed=0))
PROMPT = [5, 77, 301, 12]
N_NEW = 12
_CACHE = {}


def models(check=False):
    return LM(MODEL, check=check, cache=_CACHE), LM(MODEL, n_layers=1, check=check, cache=_CACHE)


def test_greedy_is_byte_exact_each_step():
    target, _ = models(check=True)          # 每一步都和参考实现逐字节对拍
    r = greedy(target, PROMPT, 6)
    assert len(r.tokens) == 6


def test_chain_matches_greedy():
    target, drafter = models()
    g = greedy(target, PROMPT, N_NEW)
    s = spec_chain(target, drafter, PROMPT, N_NEW, k=3)
    assert s.tokens == g.tokens
    assert s.rounds < N_NEW                 # 确实一次接受了不止一个 token


def test_tree_matches_greedy():
    target, drafter = models()
    g = greedy(target, PROMPT, N_NEW)
    s = spec_tree(target, drafter, PROMPT, N_NEW, depth=3, width=2)
    assert s.tokens == g.tokens
