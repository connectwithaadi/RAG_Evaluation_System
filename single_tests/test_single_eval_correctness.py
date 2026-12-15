
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()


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
        return response.content

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return response.content

    def get_model_name(self):
        return "Groq openai/gpt-oss-120b"


test_case = LLMTestCase(
    input="Where do penguins live?",
    actual_output=(
        "Penguins live in a variety of environments in the Southern Hemisphere. "
        "They are commonly associated with the icy coasts of Antarctica, "
        "but they also inhabit the cool shores of South America, "
        "southern Africa, and even the Galapagos Islands near the equator."
    ),
    expected_output=(
        "Penguins live in the Southern Hemisphere, including Antarctica, "
        "South America, southern Africa, and the Galapagos Islands."
    )
)

metric = GEval(
    name="Correctness",
    criteria=(
        "Determine whether the actual output is factually correct "
        "based on the expected output. Penalize factual inaccuracies, "
        "missing important information, and unsupported claims."
    ),
    evaluation_params=[
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT
    ],
    threshold=0.7,
    model=GroqModel()
)

metric.measure(test_case=test_case)

print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
