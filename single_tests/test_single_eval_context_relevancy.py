
from deepeval.metrics import ContextualRelevancyMetric
from deepeval.test_case import LLMTestCase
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
        "but they also inhabit South America, southern Africa, "
        "and the Galapagos Islands."
    ),
    retrieval_context=[
        "Penguins are flightless seabirds that are specially adapted "
        "for life in the Southern Hemisphere."
    ]
)

metric = ContextualRelevancyMetric(
    threshold=0.7,
    model=GroqModel()
)

metric.measure(test_case)

print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
