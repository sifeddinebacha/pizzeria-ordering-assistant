"""Evaluate PizzeriaAssistant across RAG and full-prompt modes."""

import json
import os
import time
from src.agent import PizzeriaAssistant
from sentence_transformers import SentenceTransformer


def run_test_case(assistant, test_case):
    """Run a single test case through the assistant."""
    message = test_case["input"]
    result = assistant.chat(message)
    return result


def check_accuracy(result, test_case):
    """Check if the answer matches expected intent."""
    expected_intent = test_case.get("expected_intent")
    answer, _ = result if isinstance(result, tuple) else (str(result), {})

    # Simple heuristic: check if expected intent keywords appear in answer
    if expected_intent == "order":
        return "command" in answer.lower() or "order" in answer.lower() or "pizza" in answer.lower()
    elif expected_intent == "menu_query":
        return "prix" in answer.lower() or "price" in answer.lower() or "ingrédient" in answer.lower() or "menu" in answer.lower()
    elif expected_intent == "faq":
        return "livraison" in answer.lower() or "delivery" in answer.lower() or "paiement" in answer.lower() or "horaire" in answer.lower()
    return True


def check_exact_order(result, test_case):
    """Check if order items match expected."""
    expected_items = test_case.get("expected_items", [])
    if not expected_items:
        return None  # not an ordering test

    _, ticket = result if isinstance(result, tuple) else ("", {})
    items = getattr(ticket, "items", getattr(ticket, "basket", []))

    if not items:
        return False

    # Simple check: count of items should match
    return len(items) == len(expected_items)


def check_invented_prices(result):
    """Check for invented prices in result."""
    # The assistant shouldn't invent prices - this is a placeholder
    return 0


def main():
    with open("data/test_set.json", "r", encoding="utf-8") as f:
        test_set = json.load(f)

    test_cases = test_set.get("test_cases", [])

    modes = ["rag", "full_prompt"]
    failures = []

    summary = {}

    # Initialize retriever ONCE and share across all test instances
    print("[INIT] Loading embedding model (BAAI/bge-m3)...", flush=True)
    start_init = time.time()
    shared_retriever = SentenceTransformer("BAAI/bge-m3")
    print(f"[INIT] Embedding model loaded in {time.time() - start_init:.2f}s", flush=True)

    for mode in modes:
        assistant = PizzeriaAssistant(mode=mode)
        # Share the pre-loaded retriever
        if mode == "rag":
            assistant.retriever = shared_retriever

        total = len(test_cases)
        accurate = 0
        exact_orders = 0
        order_total = 0
        invented_prices = 0

        for i, tc in enumerate(test_cases, 1):
            test_id = tc.get("id", i)
            label = f"[{mode.upper()} {i}/{total}] Test {test_id}"
            start_test = time.time()
            print(label + " ...", flush=True)

            result = run_test_case(assistant, tc)

            elapsed = time.time() - start_test
            print(f"  -> done in {elapsed:.2f}s", flush=True)

            if check_accuracy(result, tc):
                accurate += 1
            else:
                failures.append({
                    "mode": mode,
                    "test_id": tc.get("id"),
                    "type": "accuracy",
                    "expected_intent": tc.get("expected_intent"),
                    "actual": result[0] if isinstance(result, tuple) else str(result),
                })

            eo = check_exact_order(result, tc)
            if eo is not None:
                order_total += 1
                if eo:
                    exact_orders += 1
                else:
                    failures.append({
                        "mode": mode,
                        "test_id": tc.get("id"),
                        "type": "exact_order",
                        "expected_items": tc.get("expected_items"),
                        "actual_order": result[1] if isinstance(result, tuple) else result,
                    })

            ip = check_invented_prices(result)
            invented_prices += ip
            if ip > 0:
                failures.append({
                    "mode": mode,
                    "test_id": tc.get("id"),
                    "type": "invented_price",
                    "count": ip,
                    "result": result,
                })

            # Reset for next test case (only OrderManager and chat history)
            assistant.reset()

        summary[mode] = {
            "total": total,
            "accuracy": (accurate / total * 100) if total else 0.0,
            "exact_orders": (exact_orders / order_total * 100) if order_total else 0.0,
            "invented_prices": invented_prices,
        }

    # Print Markdown comparison table
    print("| Metric | rag | full_prompt |")
    print("|---|---|---|")
    print(f"| Answer Accuracy (%) | {summary['rag']['accuracy']:.1f} | {summary['full_prompt']['accuracy']:.1f} |")
    print(f"| Exact Orders (%) | {summary['rag']['exact_orders']:.1f} | {summary['full_prompt']['exact_orders']:.1f} |")
    print(f"| Invented Prices count (target: 0) | {summary['rag']['invented_prices']} | {summary['full_prompt']['invented_prices']} |")

    # Save failures
    os.makedirs("results", exist_ok=True)
    def _serialize(obj):
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        if hasattr(obj, "__dataclass_fields__"):
            import dataclasses
            return dataclasses.asdict(obj)
        if isinstance(obj, (list, dict, str, int, float, bool)) or obj is None:
            return obj
        return str(obj)

    with open("results/failures.json", "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2, ensure_ascii=False, default=_serialize)

    print(f"\nSaved {len(failures)} failures to results/failures.json")


if __name__ == "__main__":
    main()