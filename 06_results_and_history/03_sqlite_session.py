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

from agents import SQLiteSession

assistant = Agent(
    name="Memory Assistant",
    instructions=(
        "You are a helpful assistant. Remember details from earlier messages "
        "in this same conversation and use them when answering follow-up questions."
    ),
    model=model
)

if __name__ == "__main__":
    # Use the same session ID to continue the same conversation later.
    session = SQLiteSession(
        "student_thread_01",
        "conversation_history.db"
    )

    print("Chat started. Type 'exit' to stop.\n")

    while True:
        user_message = input("You: ").strip()

        if user_message.lower() == "exit":
            break

        result = Runner.run_sync(
            assistant,
            user_message,
            session=session
        )

        print("\nAssistant:", result.final_output, "\n")

    print("Chat ended. Start this file again to test saved history.")
