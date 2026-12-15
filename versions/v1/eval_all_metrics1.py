
import json
from pathlib import Path
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from deepeval.models import DeepEvalBaseLLM

from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval
)

from deepeval.test_case import LLMTestCase, SingleTurnParams


load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# 1. Custom Groq Evaluation Model
# ==========================================

class GroqModel(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0,
            reasoning_effort="low"
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return str(response.content)

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return str(response.content)

    def get_model_name(self):
        return "Groq openai/gpt-oss-120b"


# Reuse the same evaluator
groq_model = GroqModel()


# ==========================================
# 2. Load Evaluation Results
# ==========================================

with open(BASE_DIR / "results1.jsonl", "r", encoding="utf-8") as file:
    results = [json.loads(line) for line in file]


evaluated_results = []


# ==========================================
# 3. Evaluate Every Test Case
# ==========================================

for i, result in enumerate(results, start=1):

    print(f"\nEvaluating test {i}/{len(results)}")

    test_case = LLMTestCase(
        input=result["question"],
        actual_output=result["actual_answer"],
        expected_output=result["expected_answer"],
        retrieval_context=[result["context"]]
    )

    # Initialize metrics with Groq

    answer_relevancy = AnswerRelevancyMetric(
        threshold=0.7,
        model=groq_model
    )

    faithfulness = FaithfulnessMetric(
        threshold=0.7,
        model=groq_model
    )

    context_relevancy = ContextualRelevancyMetric(
        threshold=0.7,
        model=groq_model
    )

    correctness = GEval(
        name="Correctness",
        criteria=(
            "Determine whether the actual output is factually correct "
            "based on the expected output. Evaluate factual accuracy, "
            "missing important information, and unsupported claims."
        ),
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT
        ],
        threshold=0.7,
        model=groq_model
    )

    # Run evaluations

    answer_relevancy.measure(test_case)
    faithfulness.measure(test_case)
    context_relevancy.measure(test_case)
    correctness.measure(test_case)

    # Store evaluation results

    evaluated_result = {
        **result,
        "answer_relevancy": answer_relevancy.score,
        "faithfulness": faithfulness.score,
        "context_relevancy": context_relevancy.score,
        "correctness": correctness.score
    }

    evaluated_results.append(evaluated_result)

    # Print scores

    print("Answer Relevancy:", answer_relevancy.score)
    print("Faithfulness:", faithfulness.score)
    print("Contextual Relevancy:", context_relevancy.score)
    print("Correctness:", correctness.score)


# ==========================================
# 4. Save Evaluated Results
# ==========================================

output_path = BASE_DIR / "evaluated_results1.jsonl"

with open(output_path, "w", encoding="utf-8") as file:

    for result in evaluated_results:
        file.write(json.dumps(result) + "\n")


print(f"\nDone! Results saved to {output_path}")
