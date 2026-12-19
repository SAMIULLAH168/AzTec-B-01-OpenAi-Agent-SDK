import os
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel
from pydantic import BaseModel
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
base_url = os.getenv("base_url")

if not api_key:  
    raise ValueError("GEMINI_API_KEY is missing")

client = AsyncOpenAI(
    api_key=api_key,
    base_url=base_url
)

class PizzaOrder(BaseModel):
    item: str
    quantity: int
    extra_cheese: bool

agent = Agent(
    name="Pizza Order Assistant",
    instructions="Extract the pizza order details from the user message.",
    model=OpenAIChatCompletionsModel(model="gemini-3.5-flash-lite", openai_client=client),
    output_type=PizzaOrder

)

query = input("query input: ")
result = Runner.run_sync(agent, query)

print(result.final_output.item)
print(result.final_output.quantity)
print(result.final_output.extra_cheese)