import json
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from src.config import settings
from src.graph import app_graph

DATASET_PATH = Path(__file__).parent / "eval_dataset.json"


def run_eval() -> None:
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    metrics = {
        "intent": [0, 0],
        "source": [0, 0],
        "keywords": [0, 0],
        "abstention": [0, 0],
    }
    latencies: list[float] = []
    failures: list[str] = []

    for case in cases:
        case_id = case["id"]
        config = {
            "configurable": {"thread_id": f"eval_{case_id}"},
            "recursion_limit": settings.recursion_limit,
        }

        start = time.perf_counter()
        result = None
        for turn in case["turns"]:
            result = app_graph.invoke(
                {"messages": [HumanMessage(content=turn)]},
                config=config,
            )
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        answer = result["messages"][-1].content
        answer_lower = answer.lower()
        intent = result["intent"]
        sources = result.get("sources", [])
        answered = result.get("answered", True)

        case_issues: list[str] = []

        # 1. Routing check
        if "expected_intent" in case:
            metrics["intent"][1] += 1
            if intent == case["expected_intent"]:
                metrics["intent"][0] += 1
            else:
                case_issues.append(f"intent={intent!r} (expected {case['expected_intent']!r})")

        # 2. Source citation check
        if "expected_source" in case:
            metrics["source"][1] += 1
            if any(case["expected_source"] in s for s in sources):
                metrics["source"][0] += 1
            else:
                case_issues.append(f"sources={sources} (expected {case['expected_source']!r})")

        # 3. Fact keyword checks
        has_kw_check = "expected_any_keywords" in case or "expected_all_keywords" in case
        if has_kw_check:
            metrics["keywords"][1] += 1
            ok_any = True
            ok_all = True
            if "expected_any_keywords" in case:
                ok_any = any(kw.lower() in answer_lower for kw in case["expected_any_keywords"])
            if "expected_all_keywords" in case:
                ok_all = all(kw.lower() in answer_lower for kw in case["expected_all_keywords"])

            if ok_any and ok_all:
                metrics["keywords"][0] += 1
            else:
                case_issues.append(f"missing expected keywords in answer: {answer[:100]!r}")

        # 4. Abstention / Grounding check
        if "expected_answered" in case:
            metrics["abstention"][1] += 1
            if answered == case["expected_answered"]:
                metrics["abstention"][0] += 1
            else:
                case_issues.append(f"answered={answered} (expected {case['expected_answered']})")

        status = "PASS" if not case_issues else "FAIL"
        print(f"[{status}] {case_id:<28} ({elapsed:.2f}s) | intent={intent}")
        if case_issues:
            for issue in case_issues:
                print(f"       -> {issue}")
            failures.append(case_id)

    # Summary Scorecard
    print("\n================ EVAL SCORECARD ================")
    for name, (passed, total) in metrics.items():
        pct = (100.0 * passed / total) if total else 0.0
        print(f"  {name.capitalize():<14}: {passed}/{total} ({pct:.0f}%)")
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"  Avg Latency   : {avg_latency:.2f}s / case")
    print(f"  Cases Passed  : {len(cases) - len(failures)}/{len(cases)}")
    print("================================================")


if __name__ == "__main__":
    run_eval()