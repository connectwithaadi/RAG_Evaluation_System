# 🤖 RAG Evaluation System

### Build. Evaluate. Improve. Your RAG Pipelines.

An end-to-end **RAG Evaluation Platform** built using Python, LangChain, DeepEval, OpenAI, Groq, and Streamlit. Evaluate LLM-generated answers, measure retrieval quality, track experiments, and visualize performance through an interactive dashboard.


---

## 📌 Overview

Building a RAG chatbot is only the first step. The real challenge is knowing whether the system generates accurate, relevant, and contextually grounded answers.

**How do we measure the quality of a RAG system?**

This project addresses that challenge by implementing a complete evaluation workflow using DeepEval.

The system builds a PDF-based RAG application around a penguin knowledge base, generates answers for a 20-question evaluation dataset, and measures performance using multiple LLM evaluation metrics.

It also includes experiment tracking, comparative analysis, and an interactive Streamlit dashboard to monitor and inspect evaluation results.

## ✨ Key Features

- PDF document ingestion and text extraction using PyMuPDF.
- Document chunking and embedding generation.
- Semantic search using LangChain InMemoryVectorStore.
- LangChain-based RAG agent with retrieval tools.
- Structured responses using Pydantic.
- 20-question evaluation dataset.
- Automated evaluation using DeepEval.
- Four LLM evaluation metrics.
- Groq-powered evaluation model.
- JSONL-based evaluation result storage.
- Experiment tracking and comparison.
- Performance summaries and pass-rate analysis.
- Interactive Streamlit evaluation dashboard.
- Best-performing experiment identification by metric.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Penguins PDF] --> B[PDF Text Extraction]
    B --> C[Document Chunking]
    C --> D[Embedding Generation]
    D --> E[InMemory Vector Store]
    E --> F[RAG Agent]

    G[Evaluation Dataset - 20 Questions] --> H[Evaluation Runner]
    F --> H

    H --> I[Generated Answers + Retrieved Context]
    I --> J[DeepEval Evaluation]

    J --> K[Answer Relevancy]
    J --> L[Faithfulness]
    J --> M[Contextual Relevancy]
    J --> N[GEval Correctness]

    K --> O[Evaluation Results]
    L --> O
    M --> O
    N --> O

    O --> P[Experiment Tracking]
    P --> Q[Experiment Comparison]
    Q --> R[Streamlit Dashboard]
```

## ⚙️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| LangChain | RAG pipeline and agent |
| OpenAI Embeddings | Document embeddings |
| Groq | LLM inference and evaluation |
| DeepEval | LLM evaluation framework |
| PyMuPDF | PDF text extraction |
| Pydantic | Structured output validation |
| Streamlit | Interactive dashboard |
| Pandas | Evaluation data analysis |
| JSONL | Dataset and result storage |
| uv | Dependency management |

## 📊 Evaluation Metrics

The system evaluates RAG performance using four DeepEval metrics.

| Metric | Description |
|---|---|
| Answer Relevancy | Measures whether the generated answer addresses the user's question. |
| Faithfulness | Checks whether the generated answer is supported by retrieved context. |
| Contextual Relevancy | Measures the relevance of retrieved context to the question. |
| Correctness (GEval) | Evaluates factual correctness against the expected answer. |

**Evaluation Threshold: 0.70**

Each evaluation test case is measured against all four metrics, and the scores are stored for further analysis.

## 🧪 Experiment Tracking & Results

Three evaluation runs are maintained to analyze the performance of the RAG pipeline.

### Experiment Comparison

| Experiment | Retriever K (stored) | Test Cases | Answer Relevancy | Faithfulness | Context Relevancy | Correctness |
|---|---:|---:|---:|---:|---:|---:|
| experiment_v1_k3 | 3 | 20 | 0.988 | 1.000 | 0.733 | 0.900 |
| experiment_v2_k1 | 3 | 20 | 1.000 | 1.000 | 0.781 | 0.915 |
| experiment_v3_k2 | 3 | 20 | 1.000 | 1.000 | 0.787 | 0.890 |

### Key Observations

- Answer Relevancy reached 1.000 in V2 and V3.
- Faithfulness achieved 1.000 across all three runs.
- Contextual Relevancy improved from 0.733 to 0.787.
- Correctness achieved its highest score of 0.915 in V2.

*Note: These are saved evaluation snapshots. The experiment labels and stored retriever_k metadata should be verified against the actual retrieval configuration before interpreting them as different top-k settings.*

## 📈 Interactive Streamlit Dashboard

The project includes an interactive dashboard for monitoring and comparing saved evaluation runs.

### 1. Saved Evaluation Runs

View all experiment runs and compare their evaluation metrics in one place.

![Saved Evaluation Runs](screenshots/Screenshot_1.png)

### 2. Inspect Individual Experiments

Select an experiment and inspect its retriever configuration, number of test cases, and individual evaluation scores.

![Inspect Experiment](screenshots/Screenshot_2.png)

### 3. Best Score By Metric

Identify which experiment achieved the highest score for each evaluation metric.

![Best Score By Metric](screenshots/Screenshot_3.png)

### 4. Metric Comparison

Visualize evaluation performance across different experiment runs.

![Metric Comparison](screenshots/Screenshot_4.png)

## 📂 Project Structure

```text
RAG_Evaluation_System/
│
├── RAG1/
│   ├── agent.py
│   ├── tools.py
│   ├── indexing.py
│   ├── file_reader.py
│   ├── prompts.py
│   └── objects.py
│
├── pdfs/
│   └── Penguins_ACL.pdf
│
├── screenshots/
│   ├── Screenshot_1.png
│   ├── Screenshot_2.png
│   ├── Screenshot_3.png
│   └── Screenshot_4.png
│
├── single_tests/
│   ├── test_single_eval_answer_relevancy.py
│   ├── test_single_eval_faithfulness.py
│   ├── test_single_eval_context_relevancy.py
│   └── test_single_eval_correctness.py
│
├── src/
│   └── rag_evaluation_system/
│
├── versions/
│   ├── v1/
│   │   ├── eval_runner1.py
│   │   ├── eval_all_metrics1_fast.py
│   │   ├── evaluation_summary1.py
│   │   └── evaluation results
│   │
│   ├── v2/
│   │   ├── eval_runner2.py
│   │   ├── eval_all_metrics2_fast.py
│   │   ├── evaluation_summary2.py
│   │   └── evaluation results
│   │
│   └── v3/
│       ├── eval_runner3.py
│       ├── eval_all_metrics3_fast.py
│       ├── evaluation_summary3.py
│       └── evaluation results
│
├── eval_dataset.jsonl
├── experiment_v1.jsonl
├── experiment_v2.jsonl
├── experiment_v3.jsonl
│
├── compare_experiments.py
├── save_experiment.py
├── dashboard.py
├── main.py
├── pyproject.toml
├── uv.lock
├── .env.example
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.12+
- uv package manager
- Required API credentials

### 1. Clone the Repository

```bash
git clone https://github.com/connectwithaadi/RAG_Evaluation_System.git

cd RAG_Evaluation_System
```

### 2. Install Dependencies

```bash
uv sync
```

### 3. Configure Environment Variables

Create a `.env` file in the project root.

```env
OPENAI_API_KEY=your_openai_api_key
GROQ_API_KEY=your_groq_api_key
```

Never commit your actual API keys to GitHub.

### 4. Run Individual Evaluation Tests

```bash
uv run --env-file .env python single_tests/test_single_eval_answer_relevancy.py
```

Other individual metric examples are available in the `single_tests/` directory.

### 5. Run Complete Evaluation Pipeline

Example using V3:

```bash
uv run --env-file .env python versions/v3/eval_runner3.py

uv run --env-file .env python versions/v3/eval_all_metrics3_fast.py

uv run python versions/v3/evaluation_summary3.py
```

The workflow generates RAG answers, evaluates them using DeepEval, and produces evaluation summaries.

### 6. Launch the Dashboard

```bash
uv run streamlit run dashboard.py
```

The dashboard opens in your browser and displays the saved evaluation experiments.

## 🔍 What This Project Demonstrates

This project demonstrates practical AI engineering concepts:

- Retrieval-Augmented Generation architecture.
- LLM-as-a-Judge evaluation.
- Automated evaluation pipelines.
- Retrieval and answer quality assessment.
- Dataset-driven testing.
- Experiment tracking and benchmarking.
- Structured data processing with JSONL.
- Interactive AI performance monitoring.
- Metric-based RAG optimization.

## ⚠️ Important Notes

- The evaluation dataset contains 20 questions focused on a single penguin PDF.
- The vector store is in-memory and rebuilt when indexing is initialized.
- DeepEval uses LLM-based judges, so scores may vary between runs.
- API usage may incur costs.
- Saved experiment scores are snapshots, not guaranteed reproducible benchmarks.
- The three saved runs use the same RAG implementation.
- Check the retrieval configuration and file paths before running new experiments.

## 🔮 Future Improvements

- Add larger and more diverse evaluation datasets.
- Compare different embedding models.
- Experiment with chunk sizes and retrieval configurations.
- Add retrieval precision and recall metrics.
- Store detailed evaluation reasons and failed test cases.
- Introduce automated regression testing.
- Add experiment history and trend visualization.
- Support multiple document formats and knowledge bases.

## 👨‍💻 Author

<p align="center">
  <b>ConnectWithAadi</b>
  <br/>
  AI Engineering | Generative AI | RAG | LLM Evaluation | Backend Development
  <br/><br/>
  <a href="https://github.com/connectwithaadi">
    GitHub Profile
  </a>
  &nbsp; | &nbsp;
  <a href="https://github.com/connectwithaadi/RAG_Evaluation_System">
    Project Repository
  </a>
</p>

---

<p align="center">
  ⭐ If you find this project useful, consider giving it a star!
  <br/>
  <b>Built with curiosity and a passion for AI Engineering.</b>
</p>
