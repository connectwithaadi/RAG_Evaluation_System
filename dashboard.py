
import json
from pathlib import Path

import pandas as pd
import streamlit as st


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

EXPERIMENT_FILES = [
    PROJECT_ROOT / "versions" / "v3" / "experiment_v3.jsonl",
]

METRIC_COLUMNS = [
    "Answer Relevancy",
    "Faithfulness",
    "Context Relevancy",
    "Correctness",
]


# ==========================================
# 2. LOAD EXPERIMENT DATA
# ==========================================

def load_experiment(path: Path) -> dict:

    with path.open("r", encoding="utf-8") as file:
        content = file.read().strip()

    if not content:
        raise ValueError(f"Empty experiment file: {path.name}")

    # Supports one JSON object or JSONL records
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in content.splitlines() if line.strip()]

        if len(records) != 1:
            raise ValueError(
                f"{path.name} must contain exactly one experiment summary."
            )

        data = records[0]

    return data


# ==========================================
# 3. BUILD DATAFRAME
# ==========================================

def build_dataframe(experiments: list[dict]) -> pd.DataFrame:

    rows = []

    for experiment in experiments:

        metrics = experiment["metrics"]

        rows.append({
            "Run": experiment["experiment"],
            "Retriever k": experiment["retriever_k"],
            "Test Cases": experiment["number_of_test_cases"],
            "Answer Relevancy": metrics.get("answer_relevancy"),
            "Faithfulness": metrics.get("faithfulness"),
            "Context Relevancy": metrics.get("context_relevancy"),
            "Correctness": metrics.get("correctness"),
        })

    return pd.DataFrame(rows)


# ==========================================
# 4. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RAG Evaluation Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================
# 5. DASHBOARD HEADER
# ==========================================

st.title("🤖 RAG Evaluation Dashboard")

st.caption(
    "Evaluate, compare and monitor the performance "
    "of different RAG experiments using DeepEval."
)

st.divider()


# ==========================================
# 6. CHECK EXPERIMENT FILES
# ==========================================

missing_files = [
    path for path in EXPERIMENT_FILES
    if not path.exists()
]

if missing_files:

    st.error("Some experiment summary files are missing.")

    for path in missing_files:
        st.write(f"❌ {path}")

    st.stop()


# ==========================================
# 7. LOAD ALL EXPERIMENTS
# ==========================================

try:

    experiments = [
        load_experiment(path)
        for path in EXPERIMENT_FILES
    ]

    df = build_dataframe(experiments)

except (ValueError, KeyError, json.JSONDecodeError) as error:

    st.error(f"Error loading experiment data: {error}")
    st.stop()


if df.empty:
    st.warning("No experiment data available.")
    st.stop()


# ==========================================
# 8. OVERALL PERFORMANCE
# ==========================================

st.subheader("📊 Overall Performance")

total_experiments = len(df)

avg_scores = df[METRIC_COLUMNS].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Experiments",
    total_experiments
)

col2.metric(
    "Avg Answer Relevancy",
    f"{avg_scores['Answer Relevancy']:.3f}"
)

col3.metric(
    "Avg Faithfulness",
    f"{avg_scores['Faithfulness']:.3f}"
)

col4.metric(
    "Avg Correctness",
    f"{avg_scores['Correctness']:.3f}"
)


st.divider()


# ==========================================
# 9. EXPERIMENT COMPARISON TABLE
# ==========================================

st.subheader("📋 Saved Evaluation Runs")

st.dataframe(
    df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Answer Relevancy": st.column_config.NumberColumn(
            format="%.3f"
        ),
        "Faithfulness": st.column_config.NumberColumn(
            format="%.3f"
        ),
        "Context Relevancy": st.column_config.NumberColumn(
            format="%.3f"
        ),
        "Correctness": st.column_config.NumberColumn(
            format="%.3f"
        ),
    },
)


st.divider()


# ==========================================
# 10. METRIC COMPARISON CHART
# ==========================================

st.subheader("📈 Metric Comparison")

chart_df = df.set_index("Run")[METRIC_COLUMNS]

st.bar_chart(
    chart_df,
    use_container_width=True
)


st.divider()


# ==========================================
# 11. INSPECT INDIVIDUAL EXPERIMENT
# ==========================================

st.subheader("🔍 Inspect Experiment")

selected_run = st.selectbox(
    "Select an experiment",
    df["Run"].tolist()
)

selected_row = df[df["Run"] == selected_run].iloc[0]


# Experiment information

st.markdown(f"### {selected_run}")

info_col1, info_col2 = st.columns(2)

info_col1.metric(
    "Retriever K",
    int(selected_row["Retriever k"])
)

info_col2.metric(
    "Test Cases",
    int(selected_row["Test Cases"])
)


# Individual metric scores

st.markdown("#### Evaluation Metrics")

metric_cols = st.columns(4)

for column, metric_name in zip(metric_cols, METRIC_COLUMNS):

    score = selected_row[metric_name]

    column.metric(
        metric_name,
        f"{score:.3f}" if pd.notna(score) else "N/A"
    )


st.divider()


# ==========================================
# 12. BEST SCORE BY METRIC
# ==========================================

st.subheader("🏆 Best Score By Metric")

best_rows = []

for metric_name in METRIC_COLUMNS:

    valid_scores = df[metric_name].dropna()

    if valid_scores.empty:
        continue

    best_index = valid_scores.idxmax()

    best_rows.append({
        "Metric": metric_name,
        "Best Run": df.loc[best_index, "Run"],
        "Retriever K": df.loc[best_index, "Retriever k"],
        "Score": df.loc[best_index, metric_name],
    })


best_df = pd.DataFrame(best_rows)

st.dataframe(
    best_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Score": st.column_config.NumberColumn(
            format="%.3f"
        )
    }
)


st.divider()


# ==========================================
# 13. OVERALL BEST EXPERIMENT
# ==========================================

st.subheader("🥇 Overall Best Experiment")

# Equal-weight average across available metrics
df["Overall Score"] = df[METRIC_COLUMNS].mean(axis=1)

if df["Overall Score"].notna().any():

    best_experiment = df.loc[df["Overall Score"].idxmax()]

    st.success(
        f"Best performing experiment: {best_experiment['Run']}"
    )

    best_col1, best_col2 = st.columns(2)

    best_col1.metric(
        "Overall Score",
        f"{best_experiment['Overall Score']:.3f}"
    )

    best_col2.metric(
        "Retriever K",
        int(best_experiment["Retriever k"])
    )

else:
    st.warning("No valid metric scores available.")


# ==========================================
# 14. FOOTER
# ==========================================

st.divider()

st.caption(
    "Built with Python, Streamlit, LangChain and DeepEval | "
    "RAG Evaluation System"
)
