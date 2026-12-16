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

STUDENTS = [
    {"id": 1, "name": "Ali", "course": "Python", "marks": 85},
    {"id": 2, "name": "Ahmed", "course": "Agentic AI", "marks": 92},
    {"id": 3, "name": "Sara", "course": "FastAPI", "marks": 78},
]

@function_tool
def get_student_by_name(name: str) -> str:
    """
    Goal:
        Retrieve one student's record by name.

    Arguments:
        name: Student's name.

    Returns:
        Student record or not-found message.
    """
    for student in STUDENTS:
        if student["name"].casefold() == name.strip().casefold():
            return str(student)
    return "Student not found."

@function_tool
def get_all_students() -> str:
    """
    Goal:
        Retrieve all student records.

    Arguments:
        None.

    Returns:
        All student records in readable format.
    """
    return "\n".join(str(student) for student in STUDENTS)

lookup_agent = Agent(
    name="Student Lookup Specialist",
    instructions="Use get_student_by_name to find the requested student.",
    tools=[get_student_by_name],
    model=model
)

list_agent = Agent(
    name="Student List Specialist",
    instructions="Use get_all_students to retrieve all student records.",
    tools=[get_all_students],
    model=model
)

student_manager = Agent(
    name="Student Manager",
    instructions=(
        "You are the main student management agent. Use Student Lookup Specialist "
        "for a particular student's details. Use Student List Specialist when the "
        "user asks for all students. You must present the final response yourself."
    ),
    tools=[
        lookup_agent.as_tool(
            tool_name="find_one_student",
            tool_description="Find a single student by name."
        ),
        list_agent.as_tool(
            tool_name="list_all_students",
            tool_description="Retrieve the complete student list."
        )
    ],
    model=model
)

if __name__ == "__main__":
    while True:
        query = input("\nEnter student query (exit to stop): ")
        if query.strip().lower() == "exit":
            break
        result = Runner.run_sync(student_manager, query)
        print("\nFinal Answer:", result.final_output)
        print("Main Agent:", result.last_agent.name)
