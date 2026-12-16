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

urdu_translator = Agent(
    name="Urdu Translator",
    instructions="Translate the given text into natural Urdu. Return only the translation.",
    model=model
)

arabic_translator = Agent(
    name="Arabic Translator",
    instructions="Translate the given text into natural Arabic. Return only the translation.",
    model=model
)

translation_manager = Agent(
    name="Translation Manager",
    instructions=(
        "You are the manager. Use the translator tools requested by the user. "
        "If multiple languages are requested, call each relevant tool and combine "
        "the results with clear language headings. You must write the final answer."
    ),
    tools=[
        urdu_translator.as_tool(
            tool_name="translate_to_urdu",
            tool_description="Translate text into Urdu."
        ),
        arabic_translator.as_tool(
            tool_name="translate_to_arabic",
            tool_description="Translate text into Arabic."
        )
    ],
    model=model
)

if __name__ == "__main__":
    while True:
        query = input("\nEnter text and target language (exit to stop): ")
        if query.strip().lower() == "exit":
            break
        result = Runner.run_sync(translation_manager, query)
        print("\nManager Response:", result.final_output)
        print("Main Agent:", result.last_agent.name)
