
import json
from pathlib import Path
from statistics import mean

BASE_DIR = Path(__file__).resolve().parent

# V3 experiment directory
V3_DIR = BASE_DIR / "versions" / "v3"

# Load evaluated results
input_path = V3_DIR / "evaluated_results3.jsonl"

with open(input_path, "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file]


# Calculate experiment metrics
metrics = [
    "answer_relevancy",
    "faithfulness",
    "context_relevancy",
    "correctness"
]

experiment_metrics = {}

for metric in metrics:

    scores = [
        result[metric]
        for result in results
        if result.get(metric) is not None
    ]

    experiment_metrics[metric] = (
        mean(scores) if scores else None
    )


# Experiment details
experiment = {
    "experiment": "experiment_v3_k3",
    "retriever_k": 3,
    "number_of_test_cases": len(results),
    "metrics": experiment_metrics
}


# Save experiment
output_path = V3_DIR / "experiment_v3.jsonl"

with open(output_path, "w", encoding="utf-8") as file:
    file.write(json.dumps(experiment, ensure_ascii=False) + "\n")


print(f"Experiment saved to {output_path}")
print("\nExperiment Summary:")

for metric, score in experiment_metrics.items():
    print(f"{metric}: {score:.3f}" if score is not None else f"{metric}: N/A")
