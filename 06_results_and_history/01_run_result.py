import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel, function_tool

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-3.5-flash-lite",
    openai_client=client
)

assistant = Agent(
    name="Student Assistant",
    instructions="You are a helpful student assistant. Explain concepts in simple language.",
    model=model
)

if __name__ == "__main__":
    query = input("Enter your question: ")
    result = Runner.run_sync(assistant, query)

    print("\n1. FINAL OUTPUT")
    print(result.final_output)

    print("\n2. LAST AGENT")
    print(result.last_agent.name)

    print("\n3. INPUT")
    print(result.input)

    print("\n4. NEW ITEMS")
    for item in result.new_items:
        print(type(item).__name__, item)

    print("\n5. RAW RESPONSES")
    print("Number of model responses:", len(result.raw_responses))

    print("\n6. CONVERSATION INPUT LIST")
    for item in result.to_input_list():
        print(item)
