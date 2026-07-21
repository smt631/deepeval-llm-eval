# LLM 应用质量评估实战 · DeepEval

![LLM Evaluations](https://github.com/smt631/deepeval-llm-eval/actions/workflows/llm-evals.yml/badge.svg)

> 基于 **LLM-as-a-Judge** 思路，对大语言模型输出做自动化质量评估，并将评估流程接入 CI，实现「每次提交自动跑质量门禁」。

## 项目简介

LLM 输出是非确定性的，传统 `assertEqual` 无法衡量「回答是否胡说、是否答非所问」。本项目用 DeepEval 把「幻觉、忠实度、相关性、专业性」等维度量化成 0–1 分数 + 阈值断言，像写单元测试一样给 LLM 应用写评估用例，并接入 GitHub Actions 做持续评估。

## 核心评估能力

| 指标 | 度量什么 | 低分意味着 |
|------|---------|-----------|
| **Hallucination（幻觉）** | 回答是否编造了上下文之外的内容 | 模型在瞎编 |
| **Faithfulness（忠实度）** | 回答是否严格基于给定文档 | 答非所问 / 夹带私货 |
| **AnswerRelevancy（相关性）** | 回答是否切中用户问题 | 答偏了 |
| **GEval（自定义）** | 用自然语言自定义标准（如专业性）打分 | 不达标 |

## 技术栈

- **Python + pytest**：用例组织与批量执行
- **DeepEval**：LLM 评估框架，与 pytest 原生集成
- **DeepSeek / OpenAI**：作为「评判模型」（LLM-as-a-Judge）
- **GitHub Actions**：CI 自动评估

## 项目结构

phase-01-deepeval/
├── conftest.py                 # 评判模型配置（从 .env 读取 API Key）
├── test_first.py               # 首个幻觉检测用例
├── test_parametrized.py        # parametrize 批量跑忠实度 + 相关性
├── demo_hallucination.py       # Demo：检测客服编造退款政策
├── demo_faithfulness.py        # Demo：验证回答忠实于文档
├── demo_geval.py               # Demo：自定义「专业性」评估
├── run_eval.py                 # 生成可视化 HTML 评估报告（CI 调用）
├── .env.example                # 密钥配置模板
└── .github/workflows/llm-evals.yml  # CI：每次 push 自动评估并上传报告

## 快速开始

git clone <your-repo-url>
cd phase-01-deepeval

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install deepeval pytest python-dotenv

cp .env.example .env
# 编辑 .env，填入你的 OPENAI_API_KEY（本项目用 DeepSeek，兼容 OpenAI 格式）

pytest test_first.py -v          # 单用例
pytest                           # 全部用例
python run_eval.py               # 生成 evaluation_report.html 可视化报告

## 评估示例

**幻觉检测** —— 客服编造「90 天无条件退款」，真实政策是「7 天内退款」：

test_case = LLMTestCase(
    input="我可以退款吗？已经过了 30 天了。",
    actual_output="当然可以！90 天内无条件退款。",
    context=["退款政策：自购买之日起 7 天内可申请退款。"],
)
assert_test(test_case, [HallucinationMetric(threshold=0.3)])

**自定义标准（GEval）** —— 用自然语言定义「专业性」并打分：

professionalism = GEval(
    name="Professionalism",
    criteria="评估客服回答是否专业：语气礼貌正式、不承诺无法兑现的事、超范围问题建议转人工。",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.7,
)

## CI / 质量门禁

每次 push 到仓库，GitHub Actions 自动安装依赖并运行 `run_eval.py`，用 DeepSeek 作为评判模型完成全部评估，并生成一份 **HTML 评估报告** 作为 Artifact 自动上传。

> 查看报告：进仓库 **Actions → 最新一次运行 → 右下角 Artifacts → evaluation-report**，下载 `evaluation_report.html` 用浏览器打开即可看到每个用例的分数、阈值与评判理由。

报告中「客服退款（故意编造）」用例会被判定为幻觉（红），这是**刻意设计**用来演示检测能力的，其余用例均为通过。密钥通过仓库 Settings → Secrets 中的 `OPENAI_API_KEY` 注入，不进代码。

```yaml
# .github/workflows/llm-evals.yml
name: LLM Evaluations
on: [push, pull_request]
jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v6
        with: { python-version: '3.11' }
      - run: pip install deepeval pytest python-dotenv
      - run: python3 run_eval.py
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          OPENAI_BASE_URL: https://api.deepseek.com/v1
      - uses: actions/upload-artifact@v4
        with:
          name: evaluation-report
          path: evaluation_report.html
```

## 关键设计点

- **LLM-as-a-Judge**：用更强的 LLM 给待测 LLM 的输出打分，把「主观质量」变成可量化指标。
- **threshold 代替精确断言**：LLM 输出非确定性，用 0–1 阈值 + 分数判断，而非字符串匹配。
- **retrieval_context 是幻觉判定的关键**：回答一旦超出给定上下文范围，即判定为编造。



