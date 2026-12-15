import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel, function_tool

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = OpenAIChatCompletionsModel(
    model="gemini-3.5-flash-lite",
    openai_client=client,
)

PRODUCTS = {
    "laptop stand": {"price": 1800, "stock": 7},
    "keyboard": {"price": 2500, "stock": 3},
    "mouse": {"price": 900, "stock": 0},
}

@function_tool
def lookup_demo_product(product_name: str) -> str:
    """Goal: Retrieve demo catalog details when the model needs product facts.
    Arguments: product_name.
    Returns: Price and stock from the mock catalog."""
    product = PRODUCTS.get(product_name.strip().casefold())
    
    if not product:
        return "Product not found in demo catalog."
    
    return f"{product_name}: PKR {product['price']}, stock {product['stock']}."

agent = Agent(
    name="Product Context Agent",
    instructions="For product price or stock questions, call lookup_demo_product. Treat its result as the source of product facts.",
    model=MODEL,
    tools=[lookup_demo_product],
)
query = input("Ask about a product: ")
result = Runner.run_sync(agent, query)
print(result.final_output)
