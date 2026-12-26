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


def test_buckets_and_parallel_compile():
    """按 N 分桶:链式投机解码每次验证的 token 数不同,都补到 {1, 2, 4, 8} 中的一档;补的行接在后面、
    真实的行看不到。各档程序用多进程并行编译。输出与不分桶时逐 token 一致,编译过的程序只有这几档。"""
    from tspc.models import LMConfig, lm_weights
    from tspc.specrun import LM, ToyModel, greedy, spec_chain
    cfg = LMConfig(n_layers=2)
    m = ToyModel(cfg, lm_weights(cfg))
    ref = greedy(LM(m, backend="ref"), [1, 2, 3], 8)
    tgt = LM(m, buckets=(1, 2, 4, 8))
    tgt.precompile(workers=4)
    assert {k[2] for k in tgt.cache} == {1, 2, 4, 8}
    r = spec_chain(tgt, LM(m, n_layers=1, buckets=(1, 2, 4, 8)), [1, 2, 3], 8, k=2)      # 验证 3 个 -> 补到 4
    assert r.tokens == ref.tokens
    assert {k[2] for k in tgt.cache} == {1, 2, 4, 8}


def test_compile_many_spawn_no_fork_warning():
    """多线程进程下调用 compile_many 不触发 Python 3.13 的 fork DeprecationWarning。"""
    import threading
    import warnings
    from tspc.driver import compile_many
    from tspc.models import lm_text

    stop = threading.Event()
    t = threading.Thread(target=stop.wait)
    t.start()
    try:
        cfg = LMConfig(n_layers=1)
        texts = [lm_text(cfg, 1), lm_text(cfg, 2)]
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            res = compile_many(texts, workers=2)
        assert len(res) == 2 and all(c.sched.makespan > 0 for c in res)
    finally:
        stop.set()
        t.join()
