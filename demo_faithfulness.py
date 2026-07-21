# demo_faithfulness.py — Demo 2：忠实度检测
# 场景：验证 AI 回答是否严格基于提供的文档内容
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric


def test_answer_faithful_to_context():
    """回答必须基于给定的上下文，不能编造"""
    test_case = LLMTestCase(
        input="产品 A 和产品 B 有什么区别？",
        actual_output="产品 A 适合个人开发者，每月 10 元。产品 B 适合企业团队，每月 100 元，"
                      "支持 10 个用户。产品 B 还支持单点登录和审计日志。",
        retrieval_context=[
            "产品 A：个人版，10 元/月，1 个用户，基础功能。",
            "产品 B：企业版，100 元/月，最多 10 个用户，包含 SSO 单点登录和审计日志功能。",
        ],
    )
    assert_test(test_case, [FaithfulnessMetric(threshold=0.8, model="deepseek-chat")])
