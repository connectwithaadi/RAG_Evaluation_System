
import json
from pathlib import Path
from statistics import mean

BASE_DIR = Path(__file__).resolve().parent

# Load evaluated results
with open(
    BASE_DIR / "evaluated_results1.jsonl",
    "r",
    encoding="utf-8"
) as file:
    results = [json.loads(line) for line in file]


metrics = [
    "answer_relevancy",
    "faithfulness",
    "context_relevancy",
    "correctness"
]

threshold = 0.7

print("\n========== RAG Evaluation Summary ==========\n")

if not results:
    print("No evaluation results found.")
    raise SystemExit(0)


for metric in metrics:

    # Ignore None scores
    scores = [
        result[metric]
        for result in results
        if result.get(metric) is not None
    ]

    total = len(results)
    evaluated = len(scores)

    if not scores:
        print(metric.replace("_", " ").title())
        print("No valid scores available.\n")
        continue

    average_score = mean(scores)

    passed = sum(score >= threshold for score in scores)
    failed = evaluated - passed

    pass_rate = (passed / evaluated) * 100

    print(metric.replace("_", " ").title())
    print(f"Average Score : {average_score:.2f}")
    print(f"Evaluated     : {evaluated}/{total}")
    print(f"Passed        : {passed}/{evaluated}")
    print(f"Failed        : {failed}/{evaluated}")
    print(f"Pass Rate     : {pass_rate:.1f}%")
    print()

print("============================================")
print("Evaluation Summary Completed!")
