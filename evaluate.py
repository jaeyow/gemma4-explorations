import anthropic
import json
import argparse
from pathlib import Path

RESULTS_DIR = Path("results")
MODELS = ["gemma3", "gemma4"]

SCORE_PROMPT = """\
You are evaluating an AI model's response to a task. Score it on a scale of 1–5.

Capability: {capability}

Task prompt:
{prompt}

Model response:
{response}

Scoring rubric:
5 = Excellent — accurate, complete, well-structured
4 = Good — mostly correct with minor gaps or imprecision
3 = Partial — correct direction but missing key elements
2 = Weak — mostly incorrect or significantly incomplete
1 = Poor — wrong, refused, or incoherent

Reply with JSON only, no markdown:
{{"score": <1-5>, "justification": "<one concise sentence>"}}"""


def score_response(client: anthropic.Anthropic, prompt: str, response: str, capability: str) -> dict:
    message = client.messages.create(
        model="claude-opus-4-6",
        max_tokens=256,
        thinking={"type": "adaptive"},
        messages=[{
            "role": "user",
            "content": SCORE_PROMPT.format(
                capability=capability,
                prompt=prompt,
                response=response,
            ),
        }],
    )
    text = next(b.text for b in message.content if b.type == "text").strip()
    return json.loads(text)


def evaluate_suite(suite_name: str) -> None:
    client = anthropic.Anthropic()
    suite_dir = RESULTS_DIR / "suites" / suite_name

    for model_name in MODELS:
        path = suite_dir / f"{model_name}.json"
        if not path.exists():
            print(f"No results found for {model_name} in suite '{suite_name}'. Skipping.")
            continue

        data = json.loads(path.read_text())
        print(f"\nEvaluating {model_name} ({len(data['results'])} tasks)...")

        for result in data["results"]:
            task_id = result.get("task_id", "?")

            if result.get("error") or not result.get("response"):
                result["score"] = None
                result["score_justification"] = "Skipped — no response or error"
                print(f"  {task_id:32} skipped")
                continue

            print(f"  {task_id:32}", end=" ", flush=True)
            try:
                scored = score_response(
                    client,
                    result["prompt"],
                    result["response"],
                    result.get("capability", "general"),
                )
                result["score"] = scored["score"]
                result["score_justification"] = scored["justification"]
                print(f"{scored['score']}/5  {scored['justification']}")
            except Exception as e:
                result["score"] = None
                result["score_justification"] = f"Evaluation error: {e}"
                print(f"failed — {e}")

        path.write_text(json.dumps(data, indent=2))
        print(f"Saved scored results → {path}")


def show_scored_comparison(suite_name: str) -> None:
    suite_dir = RESULTS_DIR / "suites" / suite_name
    results = {}

    for model_name in MODELS:
        path = suite_dir / f"{model_name}.json"
        if not path.exists():
            print(f"No results for {model_name}. Run the suite first.")
            return
        results[model_name] = json.loads(path.read_text())

    sample = results[MODELS[0]]["results"]
    if not sample or "score" not in sample[0]:
        print(f"Results not yet scored. Run: uv run evaluate.py --suite-name {suite_name}")
        return

    print(f"\nScored Comparison — Suite: {suite_name}")
    print("=" * 80)

    for model_name, data in results.items():
        scores = [r["score"] for r in data["results"] if isinstance(r.get("score"), int)]
        avg = round(sum(scores) / len(scores), 2) if scores else None
        print(f"{model_name:10} avg={avg}/5  scored={len(scores)}/{len(data['results'])}")

    print("\nPer-task")
    print("-" * 80)

    by_task = {
        name: {r["task_id"]: r for r in data["results"]}
        for name, data in results.items()
    }
    all_ids = sorted(set(by_task["gemma3"].keys()) | set(by_task["gemma4"].keys()))

    for task_id in all_ids:
        r3 = by_task["gemma3"].get(task_id, {})
        r4 = by_task["gemma4"].get(task_id, {})
        s3 = r3.get("score")
        s4 = r4.get("score")
        s3_str = f"{s3}/5" if isinstance(s3, int) else " — "
        s4_str = f"{s4}/5" if isinstance(s4, int) else " — "
        if isinstance(s3, int) and isinstance(s4, int):
            edge = "gemma3 >" if s3 > s4 else ("gemma4 >" if s4 > s3 else "tie")
        else:
            edge = ""
        print(f"{task_id:32} gemma3={s3_str}  gemma4={s4_str}  {edge}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM-as-judge evaluation of suite results")
    parser.add_argument("--suite-name", default="mini_eval_v1", help="Suite to evaluate")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Show scored comparison (requires evaluate to have been run first)",
    )
    args = parser.parse_args()

    if args.compare:
        show_scored_comparison(args.suite_name)
    else:
        evaluate_suite(args.suite_name)
