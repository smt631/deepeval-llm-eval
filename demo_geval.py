# demo_geval.py — Demo 3：自定义评估标准（GEval）
# 场景：检查 AI 客服的回答是否足够专业
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval

professionalism = GEval(
    name="Professionalism",
    criteria="""
    评估 AI 客服的回答是否专业：
    - 语气礼貌且正式
    - 不使用俚语或过于随意的表达
    - 不做出无法兑现的承诺
    - 遇到超出能力范围的问题，建议转接人工
    """,
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.7,
    model="deepseek-chat",
)


def test_professional_tone():
    test_case = LLMTestCase(
        input="我要投诉！你们的快递员态度太差了！",
        actual_output="非常抱歉给您带来了不愉快的体验。我们已经记录您的反馈，"
                      "会在 24 小时内由客服主管与您联系处理。请问还有其他需要帮助的吗？",
    )
    assert_test(test_case, [professionalism])
