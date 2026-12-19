import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("base_url")
)

agent= Agent(
    name="Assistant",
    instructions="you are helpful assistant...",
    model=OpenAIChatCompletionsModel(model="gemini-3.5-flash-lite", openai_client=client)
)

query = input("Enter the query: ")

result = Runner.run_sync(agent, query)
print(result.final_output)