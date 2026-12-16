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

catalog_agent = Agent(
    name="Catalog Specialist",
    instructions="Suggest product categories and a sensible catalog structure for the store idea.",
    model=model
)

marketing_agent = Agent(
    name="Marketing Specialist",
    instructions="Suggest a practical launch marketing plan for the store idea.",
    model=model
)

support_agent = Agent(
    name="Customer Support Specialist",
    instructions="Suggest customer support FAQs and sample return/support policies.",
    model=model
)

ecommerce_manager = Agent(
    name="E-commerce Manager",
    instructions=(
        "You are the main e-commerce manager. Use all three specialist tools: "
        "catalog, marketing and customer support. Combine their recommendations "
        "into one structured starter plan. You must write the final answer."
    ),
    tools=[
        catalog_agent.as_tool(
            tool_name="prepare_catalog",
            tool_description="Plan product categories and catalog."
        ),
        marketing_agent.as_tool(
            tool_name="prepare_marketing_plan",
            tool_description="Prepare a launch marketing plan."
        ),
        support_agent.as_tool(
            tool_name="prepare_support_plan",
            tool_description="Prepare customer support FAQs and policies."
        )
    ],
    model=model
)

if __name__ == "__main__":
    while True:
        query = input("\nDescribe your e-commerce business (exit to stop): ")
        if query.strip().lower() == "exit":
            break
        result = Runner.run_sync(ecommerce_manager, query)
        print("\nComplete Store Plan:\n", result.final_output)
        print("Main Agent:", result.last_agent.name)
