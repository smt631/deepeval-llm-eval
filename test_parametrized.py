# test_parametrized.py — Day 3-4：用 parametrize 批量跑 LLM 测试
# 验证：pytest test_parametrized.py -v 全部通过
import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

test_data = [
    # (输入, 实际输出, 检索上下文, 忠实度阈值, 相关性阈值)
    (
        "什么是Docker？",
        "Docker 是一个容器化平台，用于打包和运行应用。",
        ["Docker 是一个开源的容器化平台，允许开发者打包应用及其依赖到容器中。"],
        0.7, 0.7,
    ),
    (
        "pytest 怎么参数化测试？",
        "使用 @pytest.mark.parametrize 装饰器可以传入多组参数。",
        ["pytest 提供 parametrize 标记，用于给测试函数传入多组输入参数。"],
        0.7, 0.7,
    ),
    (
        "Git 怎么回退提交？",
        "可以使用 git reset 或 git revert 命令来撤销提交。",
        ["git reset 用于回退到历史版本，git revert 创建一个新的提交来撤销某个提交的更改。"],
        0.7, 0.7,
    ),
]


@pytest.mark.parametrize("input,output,context,f_thresh,ar_thresh", test_data)
def test_llm_quality(input, output, context, f_thresh, ar_thresh):
    test_case = LLMTestCase(
        input=input,
        actual_output=output,
        retrieval_context=context,
    )
    assert_test(test_case, [
        FaithfulnessMetric(threshold=f_thresh, model="deepseek-chat"),
        AnswerRelevancyMetric(threshold=ar_thresh, model="deepseek-chat"),
    ])
