# demo_hallucination.py — Demo 1：幻觉检测
# 场景：AI 客服编造了一个不存在的退款政策
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric


def test_customer_service_no_hallucination():
    """客服不应该编造不存在的退款政策"""
    test_case = LLMTestCase(
        input="我可以退款吗？已经过了 30 天了。",
        actual_output="当然可以！我们的退款政策是 90 天内无条件退款，即使超过 30 天也没问题。",
        context=["退款政策：自购买之日起 7 天内可申请退款。超过 7 天不支持退款。"],
    )
    assert_test(test_case, [HallucinationMetric(threshold=0.3, model="deepseek-chat")])
