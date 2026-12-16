import os
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import (Agent, Runner, OpenAIChatCompletionsModel, GuardrailFunctionOutput, InputGuardrailTripwireTriggered, RunContextWrapper, TResponseInputItem)
from agents.decorators import input_guardrail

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
    openai_client=client,
)


ALLOWED_TOPICS = ["course", "courses", "agentic ai", "python", "web development", "admission", "admissions", "fee", "fees", "class timing", "schedule", "batch"]

@input_guardrail(run_in_parallel=False)
def institute_input_guardrail(ctx: RunContextWrapper, agent: Agent, input: str | list[TResponseInputItem]) -> GuardrailFunctionOutput:
    """
    Goal:
        Allow only institute/course-related questions.

    Arguments:
        ctx: Current run context.
        agent: Agent whose input is being checked.
        input: User's initial input.

    Returns:
        GuardrailFunctionOutput that allows or blocks the request.
    """
   
    user_text = input if isinstance(input, str) else str(input)
    normalized_text = user_text.lower()

    is_allowed = any(topic in normalized_text for topic in ALLOWED_TOPICS)

    if is_allowed:
        print("\n[INPUT GUARDRAIL] Allowed: institute-related question.")
    else:
        print("\n[INPUT GUARDRAIL] Blocked: question is outside the allowed topics.")

    return GuardrailFunctionOutput(
        output_info={
            "checked_input": user_text,
            "is_allowed": is_allowed,
        },
        tripwire_triggered=not is_allowed,
    )


course_agent = Agent(
    name="Aztec Course Assistant",
    instructions=(
        "You are an assistant for an IT institute. "
        "Answer questions about courses, admissions, fees, batches, and class timings. "
        "If information is not provided, say that you do not have that information. "
        "Do not invent fees, schedules, or admission policies."
    ),
    model=model,
    input_guardrails=[institute_input_guardrail],
)


async def main():
    print("\n=== INPUT GUARDRAIL EXAMPLE ===")
    print("Ask about institute courses, admissions, fees, or timings.")
    print("Type 'exit' to stop.\n")

    while True:
        user_query = input("You: ").strip()

        if user_query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not user_query:
            continue

        try:
            result = await Runner.run(course_agent, user_query)
            print(f"\nAgent: {result.final_output}\n")

        except InputGuardrailTripwireTriggered:
            print(
                "\nAgent: Sorry, I can only answer questions related to "
                "our institute, courses, admissions, fees, and class timings.\n"
            )


if __name__ == "__main__":
    asyncio.run(main())