import os
from dotenv import load_dotenv
load_dotenv()
from openai import OpenAI, OpenAIError, AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel, RunContextWrapper, function_tool
from dataclasses import dataclass

api_key = os.getenv("GEMINI_API_KEY")

client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

@dataclass
class StudentContext:
    student_id: int
    name: str
    course: str

@function_tool
def get_my_profile(wrapper: RunContextWrapper[StudentContext]) -> str:
    print(wrapper.context)
    student = wrapper.context
    return f"ID: {student.student_id}, NAME: {student.name}, COURSE: {student.course}"