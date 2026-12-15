import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel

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

student_name = input("Student name: ")
course = input("Course: ")
level = input("Level: ")
question = input("Question: ")

# This string is sent as the model's input, so the model can read these details.
model_visible_input = f"""
Learner profile:
Name: {student_name}
Course: {course}
Level: {level}

Question: {question}
Please tailor your answer to this learner's level.
"""
agent = Agent(
    name="Learning Coach",
    instructions="Give clear, practical learning guidance.",
    model=MODEL,
)
result = Runner.run_sync(agent, model_visible_input)
print(result.final_output)
