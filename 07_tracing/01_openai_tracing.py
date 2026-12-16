import os
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import (Agent, Runner, OpenAIChatCompletionsModel, function_tool, trace, flush_traces, set_tracing_export_api_key)

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

openai_tracing_key = os.getenv("OPENAI_API_KEY")
if openai_tracing_key:
    set_tracing_export_api_key(openai_tracing_key)
else:
    print(
        "OPENAI_API_KEY is not set. The agent can still run, "
        "but traces will not be exported to the OpenAI dashboard."
    )

client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-3.5-flash-lite",
    openai_client=client,
)

COURSES = {
    "Agentic AI": "Learn to build AI agents, tools, handoffs, and automations.",
    "Web Development": "Learn frontend and backend web development.",
    "Python": "Learn Python programming from beginner to advanced level.",
}


@function_tool
def get_course_details(course_name: str) -> str:
    """
    Goal: Get details about a course.

    Arguments: course_name: Name of the course.

    Returns: Course details or a message if the course is not found.
    """
    return COURSES.get(
        course_name,
        "Course not found. Available courses: Agentic AI, Web Development, Python.",
    )


course_agent = Agent(
    name="Course Information Agent",
    instructions=(
        "You are a helpful course information assistant. "
        "Use get_course_details when a student asks about a course. "
        "Keep answers simple and beginner-friendly."
    ),
    model=model,
    tools=[get_course_details],
)

def main():
    print("\n=== OPENAI AGENTS SDK: BUILT-IN TRACING ===")
    print("Ask about a course. Type 'exit' to stop.\n")

    while True:
        user_query = input("You: ").strip()

        if user_query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if not user_query:
            continue

        # A trace groups all the operations for this workflow.
        # The SDK automatically records model calls and tool calls as spans.
        with trace(
            workflow_name="Student Course Support",
            group_id="student-course-support-demo",
            metadata={"application": "course-information"},
        ):
            result = Runner.run_sync(course_agent, user_query)

        print(f"\nAgent: {result.final_output}\n")

        # Sends buffered traces to the dashboard without waiting
        # for the background export interval.
        if openai_tracing_key:
            flush_traces()


if __name__ == "__main__":
    main()