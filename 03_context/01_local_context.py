# ---- 1. IMPORTS ----
import os  
# For reading environment variables (os.getenv)
from dotenv import load_dotenv  
# Loads key=value pairs from .env into environment
from openai import AsyncOpenAI  
# Async OpenAI SDK client (works with any OpenAI-compatible API)
from agents import Agent, Runner, OpenAIChatCompletionsModel, RunContextWrapper, function_tool  
# OpenAI Agents SDK pieces
from dataclasses import dataclass  
# Auto-generates __init__/__repr__ for simple data classes


# ---- 2. LOAD API KEY FROM .env ----
load_dotenv()  # Read .env file and put its values into environment variables
api_key = os.getenv("GEMINI_API_KEY")  # Fetch the Gemini API key
if not api_key:  # Fail fast if the key is missing
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")


# ---- 3. CREATE THE MODEL CLIENT (Gemini via OpenAI-compatible endpoint) ----
client = AsyncOpenAI(  # Create an async client
    api_key=api_key,  # Use the Gemini key
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"  # Gemini's OpenAI-compatible URL
)  # Same OpenAI SDK works with Gemini just by changing base_url + api_key


# ---- 4. DEFINE CUSTOM CONTEXT (Python-side state, NOT sent to the model) ----
@dataclass  # Auto-writes __init__ and  __repr__
class StudentContext:
    student_id: int  # Student's ID
    name: str  # Student's name
    course: str  # Student's course


# ---- 5. EXPOSE A PYTHON FUNCTION AS AN LLM TOOL ----
@function_tool  # Registers function as a callable tool; docstring becomes the tool description
def get_my_profile(wrapper: RunContextWrapper[StudentContext]) -> str:
    
    print(wrapper.context)  # Debug print — shows the StudentContext object
    student = wrapper.context  # Access the actual StudentContext passed to Runner
    return f"ID: {student.student_id}, Name: {student.name}, Course: {student.course}"  # Tool result sent back to model


# ---- 6. CREATE THE AGENT ----
agent = Agent[StudentContext](  # Type param says tools receive StudentContext
    name="Student Profile Agent",  # Human-readable label
    instructions="Use get_my_profile when asked about the current student's profile.",  # System prompt — tells model WHEN to use the tool
    model=OpenAIChatCompletionsModel(model="gemini-3.5-flash-lite", openai_client=client),  # Wrap client + model name
    tools=[get_my_profile],  # Tools the model is allowed to call
)


# ---- 7. BUILD CONTEXT, ASK THE USER, AND RUN THE AGENT ----
student_info = StudentContext(101, "Ali", "Agentic AI")  # Real context data for this run
query = input("Ask about your profile: ")  # Take the user's question from the terminal

result = Runner.run_sync(agent, query, context=student_info)  # Run agent loop synchronously; context flows into tools

print(result.final_output)  # Print the model's final natural-language answer