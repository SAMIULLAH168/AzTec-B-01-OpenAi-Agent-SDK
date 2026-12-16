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
    name="Memory Assistant",
    instructions=(
        "You are a helpful assistant. Use the conversation history to answer "
        "follow-up questions. Do not invent personal details."
    ),
    model=model
)

if __name__ == "__main__":
    conversation_history = []

    print("Chat started. Type 'exit' to stop.\n")

    while True:
        user_message = input("You: ").strip()

        if user_message.lower() == "exit":
            break

        # Previous conversation + latest user message
        current_input = conversation_history + [
            {"role": "user", "content": user_message}
        ]

        result = Runner.run_sync(assistant, current_input)

        print("\nAssistant:", result.final_output, "\n")

        # Save the full conversation for the next turn
        conversation_history = result.to_input_list()

    print("Chat ended.")
