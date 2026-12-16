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
def get_course_details(course_name: str) -> str:
    """
    Goal:
        Retrieve sample details for an institute course.

    Arguments:
        course_name: Name of the course.

    Returns:
        Course duration and topics, or a not-found message.
    """
    courses = {
        "agentic ai": "Duration: 3 months. Topics: Agents SDK, tools, handoffs and automation.",
        "python": "Duration: 2 months. Topics: Python basics, functions, OOP and APIs.",
        "fastapi": "Duration: 2 months. Topics: REST APIs, Pydantic, databases and authentication."
    }
    return courses.get(course_name.casefold(), "Course not found in the sample catalog.")

@function_tool
def get_admission_info() -> str:
    """
    Goal:
        Provide sample admission information.

    Arguments:
        None.

    Returns:
        Sample admission requirements.
    """
    return "Students can apply with basic educational details and valid contact information."

@function_tool
def get_career_guidance(skill: str) -> str:
    """
    Goal:
        Suggest beginner career directions for a skill.

    Arguments:
        skill: Skill the student wants to learn.

    Returns:
        A few beginner career directions.
    """
    return (
        f"After learning {skill}, a beginner can build portfolio projects, "
        "apply for internships, and pursue junior-level roles related to the skill."
    )

course_agent = Agent(
    name="Course Specialist",
    instructions="Use get_course_details to answer course syllabus and duration questions.",
    tools=[get_course_details],
    model=model
)

admission_agent = Agent(
    name="Admission Specialist",
    instructions="Use get_admission_info to answer admission and enrollment questions.",
    tools=[get_admission_info],
    model=model
)

career_agent = Agent(
    name="Career Specialist",
    instructions="Use get_career_guidance to answer career-path questions.",
    tools=[get_career_guidance],
    model=model
)

institute_triage = Agent(
    name="Institute Triage Agent",
    instructions=(
        "You are the institute front-desk assistant. Route course syllabus questions "
        "to Course Specialist, admission questions to Admission Specialist, and "
        "career guidance questions to Career Specialist."
    ),
    handoffs=[course_agent, admission_agent, career_agent],
    model=model
)

if __name__ == "__main__":
    while True:
        query = input("\nAsk about courses, admissions or careers (exit to stop): ")
        if query.strip().lower() == "exit":
            break

        result = Runner.run_sync(institute_triage, query)
        print("\nAssistant:", result.final_output)
        print("Handled By:", result.last_agent.name)
