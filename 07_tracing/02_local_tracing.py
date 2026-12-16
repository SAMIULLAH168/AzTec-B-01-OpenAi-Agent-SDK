import os
import json
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel, function_tool
from agents.tracing import TracingProcessor, set_trace_processors, trace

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

class LocalJSONTraceProcessor(TracingProcessor):
    """
    A small custom processor that writes trace/span events
    to a local JSON Lines file.

    For this teaching example, it stores IDs, event names and timestamps.
    It deliberately does not save prompts, model outputs or tool arguments.
    """

    def __init__(self, file_name: str = "local_traces.jsonl"):
        self.file_path = Path(file_name)

    def write_event(self, event: dict):
        event["recorded_at"] = datetime.now(timezone.utc).isoformat()

        with self.file_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def on_trace_start(self, trace):
        self.write_event({
            "event": "trace_started",
            "trace_id": trace.trace_id,
            "trace_name": trace.name,
        })

    def on_trace_end(self, trace):
        self.write_event({
            "event": "trace_finished",
            "trace_id": trace.trace_id,
            "trace_name": trace.name,
        })

    def on_span_start(self, span):
        self.write_event({
            "event": "span_started",
            "trace_id": span.trace_id,
            "span_id": span.span_id,
            "parent_id": span.parent_id,
            "span_type": span.span_data.type,
        })

    def on_span_end(self, span):
        self.write_event({
            "event": "span_finished",
            "trace_id": span.trace_id,
            "span_id": span.span_id,
            "parent_id": span.parent_id,
            "span_type": span.span_data.type,
            "started_at": str(span.started_at),
            "ended_at": str(span.ended_at),
        })

    def shutdown(self):
        # Nothing to close because each event is written immediately.
        pass

    def force_flush(self):
        # Events are written immediately, so there is no pending queue.
        pass

local_processor = LocalJSONTraceProcessor()
set_trace_processors([local_processor])


# -----------------------------
# Function Tool
# -----------------------------

STUDENTS = [
    {"name": "Ali", "course": "Python", "marks": 85},
    {"name": "Ahmed", "course": "Agentic AI", "marks": 92},
    {"name": "Sara", "course": "FastAPI", "marks": 78},
]


@function_tool
def find_student(student_name: str) -> str:
    """
    Goal:
        Find a student by name.

    Arguments:
        student_name: Student's name.

    Returns:
        Student details or a not-found message.
    """
    for student in STUDENTS:
        if student["name"].lower() == student_name.lower():
            return (
                f"Name: {student['name']}, "
                f"Course: {student['course']}, "
                f"Marks: {student['marks']}"
            )

    return f"No student found with name {student_name}."


student_agent = Agent(
    name="Student Information Agent",
    instructions=(
        "You are a student information assistant. "
        "Use find_student when the user asks about a student's record. "
        "If the student is not found, clearly say so."
    ),
    model=model,
    tools=[find_student],
)


def main():
    print("\n=== LOCAL TRACING WITH A CUSTOM PROCESSOR ===")
    print("Ask about a student. Type 'exit' to stop.\n")

    while True:
        user_query = input("You: ").strip()

        if user_query.lower() in ["exit", "quit"]:
            break

        if not user_query:
            continue

        with trace(
            workflow_name="Local Student Lookup",
            group_id="student-lookup-local-demo",
        ):
            result = Runner.run_sync(student_agent, user_query)

        print(f"\nAgent: {result.final_output}\n")
        print("Trace events saved in: local_traces.jsonl\n")


if __name__ == "__main__":
    main()
