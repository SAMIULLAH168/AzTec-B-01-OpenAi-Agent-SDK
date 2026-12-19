from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner
import os
from dotenv import load_dotenv
load_dotenv()

gemini_api_key = os.getenv('GEMINI_API_KEY')
if not gemini_api_key:
    raise ValueError("api is missing, give a valid api key here")

client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

agent = Agent(
    name="Assistant",
    instructions="You are a helpful assistant..",
    model=OpenAIChatCompletionsModel(model="gemini-3.5-flash-lite", openai_client=client),
)

query = input("Enter the query: ")

result = Runner.run_sync(agent,query)

print(result.final_output)