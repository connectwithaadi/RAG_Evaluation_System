
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# Find file anywhere inside project
def find_file(filename):

    matches = list(BASE_DIR.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"{filename} not found inside project directory."
        )

    if len(matches) > 1:
        raise ValueError(
            f"Multiple files named {filename} found: {matches}"
        )

    return matches[0]


# Load experiment files
baseline_path = find_file("baseline2.json")
experiment_path = find_file("experiment_v3.json")

with open(baseline_path, "r", encoding="utf-8") as file:
    baseline = json.load(file)

with open(experiment_path, "r", encoding="utf-8") as file:
    experiment = json.load(file)


# Experiment metadata
baseline_k = baseline.get("retriever_k", "N/A")
experiment_k = experiment.get("retriever_k", "N/A")

print("\n========== EXPERIMENT COMPARISON ==========\n")

print(f"Baseline   : {baseline.get('experiment', 'Baseline')}")
print(f"Experiment : {experiment.get('experiment', 'Experiment')}")

print(
    f"\n{'Metric':<22} "
    f"{'Baseline k='+str(baseline_k):<15} "
    f"{'Experiment k='+str(experiment_k):<17} "
    f"{'Change':<10}"
)

print("-" * 70)


# Compare metrics
for metric in baseline["metrics"]:

    baseline_score = baseline["metrics"].get(metric)
    experiment_score = experiment["metrics"].get(metric)

    if baseline_score is None or experiment_score is None:
        print(f"{metric.replace('_', ' ').title():<22} N/A")
        continue

    change = experiment_score - baseline_score

    print(
        f"{metric.replace('_', ' ').title():<22} "
        f"{baseline_score:<15.2f} "
        f"{experiment_score:<17.2f} "
        f"{change:+.2f}"
    )

print("\n==========================================")
