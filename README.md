# 阶段一：DeepEval — LLM 评估框架入门到 CI 集成（7 天）

## 本阶段目标

| # | 目标 | 验证方式 |
|---|------|---------|
| 1 | 理解 LLM 评估和传统测试的本质区别（非确定性输出 → 语义断言） | 能口头解释 |
| 2 | 掌握 DeepEval 核心指标：Hallucination / Faithfulness / AnswerRelevancy | 跑通 Demo |
| 3 | 用 pytest parametrize 批量跑 LLM 测试用例 | 代码能跑 |
| 4 | 写 3 个面试 Demo 用例，放到 GitHub | 代码可演示 |
| 5 | 接入 CI（GitHub Actions） | 推送触发自动跑 |

## Day 1-2：搭环境 + 跑通第一个用例

### 前置条件
- Python 3.9+
- OpenAI API Key（或本地 Ollama）

### 安装

```bash
pip install deepeval
```

配置 LLM 评判模型：

```bash
# 方式一：OpenAI
set OPENAI_API_KEY=sk-your-key-here

# 方式二：本地 Ollama（免费）
deepeval set-ollama llama3.2
```

### 第一个测试用例

```python
# test_first.py
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import HallucinationMetric

def test_no_hallucination():
    """验证回答是否基于给定上下文，不编造信息"""
    hallucination = HallucinationMetric(threshold=0.3)
    test_case = LLMTestCase(
        input="Python 的 GIL 是什么？",
        actual_output="GIL 是全局解释器锁，它保证同一时刻只有一个线程执行 Python 字节码。",
        context=[
            "GIL (Global Interpreter Lock) 是 CPython 中的互斥锁，"
            "确保同一时间只有一个线程持有解释器。"
        ],
    )
    assert_test(test_case, [hallucination])
```

### 运行

```bash
deepeval test run test_first.py
```

### 理解核心概念

| 传统测试 | LLM 测试 |
|---------|---------|
| 通过标准：精确匹配 | 通过标准：语义相似度（0-1 分数） |
| 断言：assertEqual | 断言：HallucinationMetric(threshold=0.3) |
| 评估维度：单一 | 评估维度：多维（相关性、忠实度、安全性……） |

**验证**：跑通 test_first.py → 能解释 threshold 的含义。

---

## Day 3-4：用 parametrize 批量跑

```python
# test_parametrized.py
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
        FaithfulnessMetric(threshold=f_thresh),
        AnswerRelevancyMetric(threshold=ar_thresh),
    ])
```

**验证**：`pytest test_parametrized.py -v` 全部通过。

---

## Day 5-6：写 3 个面试 Demo 用例

### Demo 1：幻觉检测

场景：AI 客服编造了一个不存在的退款政策。

```python
# demo_hallucination.py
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
    assert_test(test_case, [HallucinationMetric(threshold=0.3)])
```

### Demo 2：Faithfulness 忠实度

场景：验证 AI 回答是否严格基于提供的文档内容。

```python
# demo_faithfulness.py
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
    assert_test(test_case, [FaithfulnessMetric(threshold=0.8)])
```

### Demo 3：自定义评估标准（GEval）

场景：检查 AI 客服的回答是否足够专业。

```python
# demo_geval.py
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
)

def test_professional_tone():
    test_case = LLMTestCase(
        input="我要投诉！你们的快递员态度太差了！",
        actual_output="非常抱歉给您带来了不愉快的体验。我们已经记录您的反馈，"
                      "会在 24 小时内由客服主管与您联系处理。请问还有其他需要帮助的吗？",
    )
    assert_test(test_case, [professionalism])
```

**验证**：3 个 Demo 都能跑通 → 推到 GitHub。

---

## Day 7：CI 集成

### GitHub Actions 配置

```yaml
# .github/workflows/llm-evals.yml
name: LLM Evaluations

on:
  push:
    paths:
      - 'phase-01-deepeval/**'
  pull_request:

jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - name: Install dependencies
        run: pip install deepeval pytest
      - name: Run LLM evaluations
        run: deepeval test run phase-01-deepeval/ --ci
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
```

**验证**：推送代码到 GitHub → Actions 自动运行 → 通过。

---

## 本阶段面试话术

> "我用 DeepEval 来评估 LLM 输出质量。它和 pytest 原生集成，我用 parametrize 批量管理测试用例。核心指标包括幻觉检测（HallucinationMetric）、忠实度（FaithfulnessMetric）和答案相关性（AnswerRelevancyMetric）。我还用 GEval 自定义过业务相关的评估标准。整个评估流程接入了 CI，每次提交自动跑。"

## 本阶段学到的核心概念

- **LLM-as-a-Judge**：用另一个 LLM 给测试对象的输出打分
- **threshold 阈值**：LLM 输出是非确定性的，用阈值代替精确断言
- **retrieval_context**：判断幻觉的关键——回答是否超出给定上下文的范围
