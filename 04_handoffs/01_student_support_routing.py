import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel, function_tool,  set_tracing_disabled

load_dotenv()

set_tracing_disabled(True)

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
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
        Find one student's record by name.

    Arguments:
        name: Student name. Matching ignores letter case.

    Returns:
        Student ID, name, course and marks, or a not-found message.
    """
    cleaned = name.strip().casefold()
    for student in STUDENTS:
        if student["name"].casefold() == cleaned:
            return (
                f"ID: {student['id']}, Name: {student['name']}, "
                f"Course: {student['course']}, Marks: {student['marks']}"
            )
    return "Student not found."

@function_tool
def get_all_students() -> str:
    """
    Goal:
        Retrieve all student records.

    Arguments:
        None.

    Returns:
        A readable list of all students.
    """
    if not STUDENTS:
        return "No students found."
    return "\n".join(
        f"ID: {s['id']}, Name: {s['name']}, Course: {s['course']}, Marks: {s['marks']}"
        for s in STUDENTS
    )

@function_tool
def get_top_student() -> str:
    """
    Goal:
        Find the student with the highest marks.

    Arguments:
        None.

    Returns:
        The top student's record.
    """
    if not STUDENTS:
        return "No students found."
    student = max(STUDENTS, key=lambda item: item["marks"])
    return (
        f"Top Student: {student['name']}, Course: {student['course']}, "
        f"Marks: {student['marks']}"
    )

student_lookup_agent = Agent(
    name="Student Lookup Agent",
    instructions=(
        "You handle requests about one specific student. "
        "Use get_student_by_name and report only the tool result."
    ),
    tools=[get_student_by_name],
    model = OpenAIChatCompletionsModel(model="gemini-3.5-flash-lite",openai_client=client)
)

student_list_agent = Agent(
    name="Student List Agent",
    instructions=(
        "You handle requests asking for all students. "
        "Use get_all_students and present the returned records clearly."
    ),
    tools=[get_all_students],
    model = OpenAIChatCompletionsModel(model="gemini-3.5-flash-lite",openai_client=client)
)

marks_agent = Agent(
    name="Marks Agent",
    instructions=(
        "You handle questions about highest marks and student performance. "
        "Use get_top_student and report the result."
    ),
    tools=[get_top_student],
    model = OpenAIChatCompletionsModel(model="gemini-3.5-flash-lite",openai_client=client)
)

triage_agent = Agent(
    name="Student Triage Agent",
    instructions=(
        "You are the first point of contact for a student management system. "
        "If the user asks about one student's record, hand off to Student Lookup Agent. "
        "If the user asks to list everyone, hand off to Student List Agent. "
        "If the user asks about the topper or highest marks, hand off to Marks Agent."
    ),
    handoffs=[student_lookup_agent, student_list_agent, marks_agent],
    model = OpenAIChatCompletionsModel(model="gemini-3.5-flash-lite",openai_client=client)
)

if __name__ == "__main__":
    while True:
        user_query = input("\nEnter your student query (type exit to stop): ")
        if user_query.strip().lower() == "exit":
            break

        result = Runner.run_sync(triage_agent, user_query)
        print("\nAssistant:", result.final_output)
        print("Handled By:", result.last_agent.name)
