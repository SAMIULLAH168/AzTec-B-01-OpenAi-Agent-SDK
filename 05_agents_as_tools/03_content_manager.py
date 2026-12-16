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

writer_agent = Agent(
    name="Content Writer",
    instructions="Write a useful first draft based on the user's topic and audience.",
    model=model
)

reviewer_agent = Agent(
    name="Content Reviewer",
    instructions="Review the supplied draft for clarity, grammar and structure. Give actionable feedback.",
    model=model
)

content_manager = Agent(
    name="Content Manager",
    instructions=(
        "You manage content creation. First call the writer tool to create a draft. "
        "Then call the reviewer tool to review that draft. Finally, present the draft "
        "and review feedback. You remain in control and write the final response."
    ),
    tools=[
        writer_agent.as_tool(
            tool_name="write_content",
            tool_description="Write a first draft on a topic."
        ),
        reviewer_agent.as_tool(
            tool_name="review_content",
            tool_description="Review a supplied draft and suggest improvements."
        )
    ],
    model=model
)

if __name__ == "__main__":
    while True:
        query = input("\nWhat content should I create? (exit to stop): ")
        if query.strip().lower() == "exit":
            break
        result = Runner.run_sync(content_manager, query)
        print("\nFinal Content Report:\n", result.final_output)
        print("Main Agent:", result.last_agent.name)
