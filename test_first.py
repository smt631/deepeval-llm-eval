# test_first.py — Day 1-2：第一个 DeepEval 测试用例
# 验证：能跑通 HallucinationMetric，理解 threshold 的含义
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric


def test_no_hallucination():
    """验证回答是否基于给定上下文，不编造信息"""
    hallucination = HallucinationMetric(threshold=0.3, model="deepseek-chat")
    test_case = LLMTestCase(
        input="Python 的 GIL 是什么？",
        actual_output="GIL 是全局解释器锁，它保证同一时刻只有一个线程执行 Python 字节码。",
        context=[
            "GIL (Global Interpreter Lock) 是 CPython 中的互斥锁，"
            "确保同一时间只有一个线程持有解释器。"
        ],
    )
    assert_test(test_case, [hallucination])
