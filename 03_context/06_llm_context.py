import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel, function_tool

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = OpenAIChatCompletionsModel(
    model="gemini-3.5-flash-lite",
    openai_client=client,
)

from dataclasses import dataclass
from agents import RunContextWrapper

@dataclass
class LearnerContext:
    name: str
    language: str
    topic: str

def dynamic_instructions(ctx: RunContextWrapper[LearnerContext]) -> str:
    """Build instructions using local application context.
    The returned text becomes instructions visible to the model."""
    learner = ctx.context
    return (
        f"You are tutoring {learner.name}. Explain in {learner.language}. "
        f"Their current topic is {learner.topic}. Use simple examples."
    )

agent = Agent[LearnerContext](
    name="Personal Tutor",
    instructions=dynamic_instructions,
    model=MODEL,
)

context = LearnerContext("Zara", "simple Urdu", "Python functions")
question = input("Ask your tutor: ")
result = Runner.run_sync(agent, question, context=context)
print(result.final_output)
