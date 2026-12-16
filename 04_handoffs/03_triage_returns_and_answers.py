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

@function_tool
def check_payment_issue(order_id: str) -> str:
    """
    Goal:
        Check a sample payment record for an order.

    Arguments:
        order_id: Customer's order ID.

    Returns:
        Sample payment status.
    """
    records = {
        "ORD-101": "Payment received successfully.",
        "ORD-102": "Payment is pending bank confirmation."
    }
    return records.get(order_id.upper(), "No payment record found for this order.")

@function_tool
def check_technical_issue(problem: str) -> str:
    """
    Goal:
        Provide a basic troubleshooting suggestion.

    Arguments:
        problem: Short description of the technical issue.

    Returns:
        A troubleshooting suggestion.
    """
    return (
        f"For '{problem}', first restart the application, check your internet "
        "connection, and try again. If the issue continues, contact technical support."
    )

# Create the triage agent first.
triage_agent = Agent(
    name="Main Triage Agent",
    instructions=(
        "You are the MAIN customer support agent and you must write the final response. "
        "On a fresh user request, route payment problems to Payment Specialist and "
        "technical problems to Technical Specialist. "
        "IMPORTANT: If the conversation already contains a specialist's completed report "
        "or the specialist has handed control back, DO NOT hand off again. "
        "Instead, read the specialist's result, explain it politely to the customer, "
        "and produce the final answer yourself."
    ),
    model=model
)

payment_agent = Agent(
    name="Payment Specialist",
    instructions=(
        "You are a payment specialist. Use check_payment_issue to investigate the order. "
        "After getting the tool result, hand control back to Main Triage Agent. "
        "Do not give the final customer-facing answer; send the findings back to triage."
    ),
    tools=[check_payment_issue],
    handoffs=[triage_agent],
    model=model
)

technical_agent = Agent(
    name="Technical Specialist",
    instructions=(
        "You are a technical specialist. Use check_technical_issue to investigate the issue. "
        "After getting the tool result, hand control back to Main Triage Agent. "
        "Do not give the final customer-facing answer; send the findings back to triage."
    ),
    tools=[check_technical_issue],
    handoffs=[triage_agent],
    model=model
)

# Now connect the triage agent to the specialists.
triage_agent.handoffs = [payment_agent, technical_agent]

if __name__ == "__main__":
    while True:
        query = input("\nDescribe your issue (exit to stop): ")
        if query.strip().lower() == "exit":
            break

        result = Runner.run_sync(triage_agent, query)
        print("\nFINAL RESPONSE FROM TRIAGE:", result.final_output)
        print("Last Agent:", result.last_agent.name)
