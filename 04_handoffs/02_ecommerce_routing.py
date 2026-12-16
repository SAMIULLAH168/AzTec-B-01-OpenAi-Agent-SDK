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

PRODUCTS = [
    {"name": "Wireless Mouse", "price": 2500, "stock": 12},
    {"name": "Keyboard", "price": 4500, "stock": 5},
    {"name": "Headphones", "price": 6000, "stock": 0},
]

ORDERS = [
    {"order_id": "ORD-101", "customer": "Ali", "status": "Shipped"},
    {"order_id": "ORD-102", "customer": "Sara", "status": "Processing"},
]

@function_tool
def search_product(product_name: str) -> str:
    """
    Goal:
        Search for a product in the store catalog.

    Arguments:
        product_name: Product name to search for.

    Returns:
        Product price and stock status, or not found.
    """
    for product in PRODUCTS:
        if product_name.casefold() in product["name"].casefold():
            stock_status = "In stock" if product["stock"] > 0 else "Out of stock"
            return f"{product['name']}: Rs. {product['price']}, {stock_status}"
    return "Product not found."

@function_tool
def track_order(order_id: str) -> str:
    """
    Goal:
        Find the current status of an order.

    Arguments:
        order_id: Store order ID.

    Returns:
        Order ID, customer and current status.
    """
    for order in ORDERS:
        if order["order_id"].casefold() == order_id.casefold():
            return (
                f"Order: {order['order_id']}, Customer: {order['customer']}, "
                f"Status: {order['status']}"
            )
    return "Order not found."

@function_tool
def get_return_policy() -> str:
    """
    Goal:
        Return the store's sample return policy.

    Arguments:
        None.

    Returns:
        The sample return policy.
    """
    return "Items can be returned within 7 days if unused and in original packaging."

product_agent = Agent(
    name="Product Agent",
    instructions="Use search_product to answer product price and availability questions.",
    tools=[search_product],
    model=model
)

order_agent = Agent(
    name="Order Agent",
    instructions="Use track_order to answer order tracking questions. Ask for an order ID if missing.",
    tools=[track_order],
    model=model
)

returns_agent = Agent(
    name="Returns Agent",
    instructions="Use get_return_policy to explain the store's return policy.",
    tools=[get_return_policy],
    model=model
)

store_triage_agent = Agent(
    name="Store Triage Agent",
    instructions=(
        "Route product price/availability questions to Product Agent. "
        "Route order tracking questions to Order Agent. "
        "Route return/refund policy questions to Returns Agent."
    ),
    handoffs=[product_agent, order_agent, returns_agent],
    model=model
)

if __name__ == "__main__":
    while True:
        query = input("\nWelcome! Ask about products, orders or returns (exit to stop): ")
        if query.strip().lower() == "exit":
            break

        result = Runner.run_sync(store_triage_agent, query)
        print("\nAssistant:", result.final_output)
        print("Handled By:", result.last_agent.name)
