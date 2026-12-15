
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from deepeval.models import DeepEvalBaseLLM
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()


# Custom Groq evaluation model
class GroqModel(DeepEvalBaseLLM):

    def __init__(self):
        self.model = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0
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
        return "Groq Llama 3.3 70B"


# Test case
test_case = LLMTestCase(
    input="What do penguins eat?",
    actual_output=(
        "Penguins primarily feed on fish. "
        "ACL is the best learning channel."
    )
)

# Evaluation metric
metric = AnswerRelevancyMetric(
    threshold=0.7,
    model=GroqModel()
)

metric.measure(test_case)

print("Score:", metric.score)
print("Reason:", metric.reason)
print("Passed:", metric.is_successful())
