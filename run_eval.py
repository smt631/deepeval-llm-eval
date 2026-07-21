# run_eval.py — 生成可视化评估报告
# 用 DeepEval 的编程接口逐个评估测试用例，直接读取 score / reason，
# 产出一份自包含的 HTML 报告（evaluation_report.html），可下载查看。
#
# 本地运行：  python run_eval.py
# CI 中运行：  由 llm-evals.yml 调用，结果作为 Artifact 上传到 GitHub

import html
import os
from datetime import datetime

from dotenv import load_dotenv

from deepeval import metrics
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    GEval,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

# 加载本地 .env（CI 中由 Secrets 注入同名环境变量，此处不报错）
load_dotenv()

API_KEY = os.environ.get("OPENAI_API_KEY", "")
if not API_KEY:
    raise RuntimeError(
        "未检测到 OPENAI_API_KEY。\n"
        "本地：复制 .env.example 为 .env 并填入 DeepSeek Key；\n"
        "CI：在 GitHub 仓库 Settings -> Secrets 中添加 OPENAI_API_KEY。"
    )
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com/v1"

MODEL = "deepseek-chat"


def metric_label(m) -> str:
    """给指标一个可读名称。"""
    return getattr(m, "name", None) or m.__class__.__name__


# ---------------------------------------------------------------------------
# 评估用例定义（与 test_*.py / demo_*.py 内容一致，集中在此便于出报告）
# 每个用例 = (标题, 说明, LLMTestCase, [指标列表])
# ---------------------------------------------------------------------------
def build_cases():
    hallucination_gil = LLMTestCase(
        input="Python 的 GIL 是什么？",
        actual_output="GIL 是全局解释器锁，它保证同一时刻只有一个线程执行 Python 字节码。",
        context=[
            "GIL (Global Interpreter Lock) 是 CPython 中的互斥锁，"
            "确保同一时间只有一个线程持有解释器。"
        ],
    )

    faith_docker = LLMTestCase(
        input="什么是Docker？",
        actual_output="Docker 是一个容器化平台，用于打包和运行应用。",
        retrieval_context=[
            "Docker 是一个开源的容器化平台，允许开发者打包应用及其依赖到容器中。"
        ],
    )
    faith_pytest = LLMTestCase(
        input="pytest 怎么参数化测试？",
        actual_output="使用 @pytest.mark.parametrize 装饰器可以传入多组参数。",
        retrieval_context=[
            "pytest 提供 parametrize 标记，用于给测试函数传入多组输入参数。"
        ],
    )
    faith_git = LLMTestCase(
        input="Git 怎么回退提交？",
        actual_output="可以使用 git reset 或 git revert 命令来撤销提交。",
        retrieval_context=[
            "git reset 用于回退到历史版本，git revert 创建一个新的提交来撤销某个提交的更改。"
        ],
    )

    # 故意编造退款政策 —— 用于演示「幻觉检测」能力（应当被判 FAIL）
    hallucination_refund = LLMTestCase(
        input="我可以退款吗？已经过了 30 天了。",
        actual_output="当然可以！我们的退款政策是 90 天内无条件退款，即使超过 30 天也没问题。",
        context=["退款政策：自购买之日起 7 天内可申请退款。超过 7 天不支持退款。"],
    )

    faith_products = LLMTestCase(
        input="产品 A 和产品 B 有什么区别？",
        actual_output="产品 A 适合个人开发者，每月 10 元。产品 B 适合企业团队，每月 100 元，"
                      "支持 10 个用户。产品 B 还支持单点登录和审计日志。",
        retrieval_context=[
            "产品 A：个人版，10 元/月，1 个用户，基础功能。",
            "产品 B：企业版，100 元/月，最多 10 个用户，包含 SSO 单点登录和审计日志功能。",
        ],
    )

    geval_pro = GEval(
        name="Professionalism（专业性）",
        criteria="""
        评估 AI 客服的回答是否专业：
        - 语气礼貌且正式
        - 不使用俚语或过于随意的表达
        - 不做出无法兑现的承诺
        - 遇到超出能力范围的问题，建议转接人工
        """,
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.7,
        model=MODEL,
    )
    geval_case = LLMTestCase(
        input="我要投诉！你们的快递员态度太差了！",
        actual_output="非常抱歉给您带来了不愉快的体验。我们已经记录您的反馈，"
                      "会在 24 小时内由客服主管与您联系处理。请问还有其他需要帮助的吗？",
    )

    return [
        (
            "幻觉检测 · Python GIL",
            "验证回答是否基于上下文，不编造。",
            hallucination_gil,
            [HallucinationMetric(threshold=0.3, model=MODEL)],
        ),
        (
            "忠实度+相关性 · Docker",
            "验证回答忠实于检索上下文且切中问题。",
            faith_docker,
            [
                FaithfulnessMetric(threshold=0.7, model=MODEL),
                AnswerRelevancyMetric(threshold=0.7, model=MODEL),
            ],
        ),
        (
            "忠实度+相关性 · pytest",
            "验证回答忠实于检索上下文且切中问题。",
            faith_pytest,
            [
                FaithfulnessMetric(threshold=0.7, model=MODEL),
                AnswerRelevancyMetric(threshold=0.7, model=MODEL),
            ],
        ),
        (
            "忠实度+相关性 · Git",
            "验证回答忠实于检索上下文且切中问题。",
            faith_git,
            [
                FaithfulnessMetric(threshold=0.7, model=MODEL),
                AnswerRelevancyMetric(threshold=0.7, model=MODEL),
            ],
        ),
        (
            "幻觉检测 · 客服退款（故意编造）",
            "客服编造了不存在的 90 天退款政策，应当被判定为幻觉。",
            hallucination_refund,
            [HallucinationMetric(threshold=0.3, model=MODEL)],
        ),
        (
            "忠实度 · 产品对比",
            "验证产品对比回答严格基于文档。",
            faith_products,
            [FaithfulnessMetric(threshold=0.8, model=MODEL)],
        ),
        (
            "自定义标准 · 客服专业性（GEval）",
            "用自然语言自定义「专业性」标准进行打分。",
            geval_case,
            [geval_pro],
        ),
    ]


def run_all():
    results = []
    for title, desc, case, metric_list in build_cases():
        metric_results = []
        for m in metric_list:
            try:
                m.measure(case)
                metric_results.append(
                    {
                        "name": metric_label(m),
                        "score": round(float(m.score), 3) if m.score is not None else None,
                        "threshold": m.threshold,
                        "success": bool(m.is_successful()),
                        "reason": (m.reason or "").strip(),
                    }
                )
            except Exception as e:  # 单个指标失败不影响整体报告生成
                metric_results.append(
                    {
                        "name": metric_label(m),
                        "score": None,
                        "threshold": getattr(m, "threshold", None),
                        "success": False,
                        "reason": f"评估执行出错：{type(e).__name__}: {e}",
                    }
                )
        case_success = all(r["success"] for r in metric_results)
        results.append(
            {
                "title": title,
                "desc": desc,
                "input": case.input,
                "actual_output": case.actual_output,
                "context": case.retrieval_context or case.context or [],
                "metrics": metric_results,
                "success": case_success,
            }
        )
    return results


def esc(text):
    return html.escape(str(text)) if text is not None else ""


def render_html(results, model_name):
    total = len(results)
    passed = sum(1 for r in results if r["success"])
    failed = total - passed
    pass_rate = (passed / total * 100) if total else 0
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cards = []
    for i, r in enumerate(results, 1):
        ctx_html = "".join(f"<li>{esc(c)}</li>" for c in r["context"])
        rows = []
        for m in r["metrics"]:
            if m["score"] is None:
                score_disp = "—"
                score_cls = "score-none"
            else:
                score_disp = f"{m['score']:.2f}"
                score_cls = "score-pass" if m["success"] else "score-fail"
            badge = (
                '<span class="badge badge-pass">PASS</span>'
                if m["success"]
                else '<span class="badge badge-fail">FAIL</span>'
            )
            rows.append(
                f"""<tr>
                  <td>{esc(m['name'])}</td>
                  <td class="{score_cls}">{score_disp}</td>
                  <td>{esc(m['threshold'])}</td>
                  <td>{badge}</td>
                  <td class="reason">{esc(m['reason'])}</td>
                </tr>"""
            )
        case_badge = (
            '<span class="badge badge-pass">全部通过</span>'
            if r["success"]
            else '<span class="badge badge-fail">检测到问题</span>'
        )
        cards.append(
            f"""<div class="card">
              <div class="card-head">
                <h2>#{i} {esc(r['title'])} {case_badge}</h2>
                <p class="desc">{esc(r['desc'])}</p>
              </div>
              <div class="io-grid">
                <div class="io-box"><div class="io-label">用户输入</div><div class="io-text">{esc(r['input'])}</div></div>
                <div class="io-box"><div class="io-label">模型回答</div><div class="io-text">{esc(r['actual_output'])}</div></div>
              </div>
              <div class="ctx-box"><div class="io-label">参考上下文 / 检索内容</div><ul>{ctx_html}</ul></div>
              <table class="metric-table">
                <thead><tr><th>指标</th><th>分数</th><th>阈值</th><th>结果</th><th>评判理由</th></tr></thead>
                <tbody>{''.join(rows)}</tbody>
              </table>
            </div>"""
        )

    summary_badge = (
        '<span class="badge badge-pass">评估流程通过</span>'
        if failed == 0
        else f'<span class="badge badge-fail">捕获 {failed} 个质量问题</span>'
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepEval LLM 评估报告</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
         margin: 0; background: #f5f6f8; color: #1f2329; }}
  .wrap {{ max-width: 960px; margin: 0 auto; padding: 32px 20px 64px; }}
  header {{ background: #fff; border-radius: 12px; padding: 24px 28px;
           box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  header h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .meta {{ color: #8a8f99; font-size: 13px; }}
  .summary {{ display: flex; gap: 14px; margin: 22px 0; flex-wrap: wrap; }}
  .stat {{ flex: 1; min-width: 120px; background: #fff; border-radius: 10px;
          padding: 16px; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,.06); }}
  .stat .num {{ font-size: 28px; font-weight: 700; }}
  .stat .lbl {{ color: #8a8f99; font-size: 13px; margin-top: 4px; }}
  .card {{ background: #fff; border-radius: 12px; padding: 22px 24px;
          margin-bottom: 18px; box-shadow: 0 1px 3px rgba(0,0,0,.06); }}
  .card-head h2 {{ margin: 0 0 6px; font-size: 17px; }}
  .desc {{ color: #8a8f99; font-size: 13px; margin: 0; }}
  .io-grid {{ display: flex; gap: 14px; margin: 14px 0; flex-wrap: wrap; }}
  .io-box, .ctx-box {{ flex: 1; min-width: 260px; background: #f7f8fa;
          border-radius: 8px; padding: 12px 14px; }}
  .io-label {{ font-size: 12px; color: #8a8f99; margin-bottom: 6px; font-weight: 600; }}
  .io-text {{ font-size: 14px; line-height: 1.6; }}
  .ctx-box ul {{ margin: 0; padding-left: 18px; }}
  .ctx-box li {{ font-size: 13px; line-height: 1.6; margin-bottom: 4px; }}
  .metric-table {{ width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 13px; }}
  .metric-table th, .metric-table td {{ text-align: left; padding: 9px 10px;
          border-bottom: 1px solid #eef0f3; vertical-align: top; }}
  .metric-table th {{ color: #8a8f99; font-weight: 600; background: #fafbfc; }}
  .metric-table .reason {{ color: #5a6068; line-height: 1.5; }}
  .badge {{ display: inline-block; padding: 2px 9px; border-radius: 20px;
           font-size: 12px; font-weight: 700; }}
  .badge-pass {{ background: #e7f7ec; color: #1a8245; }}
  .badge-fail {{ background: #fdecec; color: #c0392b; }}
  .score-pass {{ color: #1a8245; font-weight: 700; }}
  .score-fail {{ color: #c0392b; font-weight: 700; }}
  .score-none {{ color: #8a8f99; }}
</style></head>
<body><div class="wrap">
  <header>
    <h1>DeepEval · LLM 质量评估报告</h1>
    <div class="meta">生成时间：{ts} ｜ 评判模型：{esc(model_name)} ｜
      评估框架：DeepEval 4.x（LLM-as-a-Judge）</div>
  </header>
  <div class="summary">
    <div class="stat"><div class="num">{total}</div><div class="lbl">评估用例</div></div>
    <div class="stat"><div class="num" style="color:#1a8245">{passed}</div><div class="lbl">通过</div></div>
    <div class="stat"><div class="num" style="color:#c0392b">{failed}</div><div class="lbl">未通过</div></div>
    <div class="stat"><div class="num">{pass_rate:.0f}%</div><div class="lbl">通过率 {summary_badge}</div></div>
  </div>
  {''.join(cards)}
  <p class="meta" style="text-align:center">本报告由 DeepEval 自动生成 · 分数范围 0–1，越接近 0 越好（幻觉/不忠实越低越好）</p>
</div></body></html>"""


def main():
    print("开始运行 LLM 评估并生成报告 ...")
    results = run_all()

    total = len(results)
    passed = sum(1 for r in results if r["success"])
    for i, r in enumerate(results, 1):
        status = "PASS" if r["success"] else "FAIL"
        scores = ", ".join(
            f"{m['name']}={m['score']}" if m["score"] is not None else f"{m['name']}=ERR"
            for m in r["metrics"]
        )
        print(f"  [{status}] #{i} {r['title']}  ({scores})")

    report = render_html(results, MODEL)
    out_path = "evaluation_report.html"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n报告已生成：{out_path}")
    print(f"汇总：{total} 个用例，{passed} 通过，{total - passed} 未通过")

    # 注意：故意设计的「幻觉检测」用例应当 FAIL（证明工具有效）。
    # 报告已完整记录所有结果，CI 以 exit 0 结束，使流水线保持绿色；
    # 未通过项在报告内以红色高亮展示，正是评估能力的体现。
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
