import os
from typing import Any
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MONGODB_URI = os.getenv("MONGODB_URI")
DB_NAME = os.getenv("DB_NAME", "agent_tools_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "students")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")

if not MONGODB_URI:
    raise ValueError("MONGODB_URI is missing. Add it to your .env file.")


# ---------------------------------------------------------
# MongoDB connection
# ---------------------------------------------------------

mongo_client = MongoClient(MONGODB_URI)
database = mongo_client[DB_NAME]
students_collection = database[COLLECTION_NAME]

# Verify that MongoDB is reachable before starting the agent.
mongo_client.admin.command("ping")
print("MongoDB connected successfully!")


def serialize_student(student: dict[str, Any]) -> dict[str, Any]:
    """Convert MongoDB's ObjectId into a string for readable tool output."""
    student["_id"] = str(student["_id"])
    return student


# CREATE tool


@function_tool
def create_student(name: str, email: str, course: str) -> str:
    """
    Purpose:
        Create a new student document in the MongoDB students collection.

    Args:
        name: Full name of the student.
        email: Student's email address. It should be unique.
        course: Name of the course in which the student is enrolled.

    Returns:
        A success message containing the new MongoDB document ID,
        or a message explaining that the student could not be created.
    """
    try:
        existing_student = students_collection.find_one({"email": email})

        if existing_student:
            return f"A student with email '{email}' already exists."

        student_data = {
            "name": name,
            "email": email,
            "course": course,
        }

        result = students_collection.insert_one(student_data)

        return "Student created successfully. " f"Student ID: {result.inserted_id}"

    except PyMongoError as error:
        return f"MongoDB error while creating student: {error}"


# READ tool
@function_tool
def get_students(search_text: str = "") -> str:
    """
    Purpose:
        Read student records from MongoDB. Search can match student name,
        email, or course. Leave search_text empty to return all records.

    Args:
        search_text: Optional text to search in name, email, and course.

    Returns:
        A readable list of matching student documents, or a message
        when no records are found.
    """
    try:
        if search_text.strip():
            query = {
                "$or": [
                    {"name": {"$regex": search_text, "$options": "i"}},
                    {"email": {"$regex": search_text, "$options": "i"}},
                    {"course": {"$regex": search_text, "$options": "i"}},
                ]
            }
        else:
            query = {}

        students = [
            serialize_student(student)
            for student in students_collection.find(query).limit(50)
        ]

        if not students:
            return "No matching student records were found."

        return str(students)

    except PyMongoError as error:
        return f"MongoDB error while reading students: {error}"


# UPDATE tool
@function_tool
def update_student(email: str, new_name: str = "", new_course: str = "") -> str:
    """
    Purpose:
        Update a student's name or course using their existing email address.

    Args:
        email: Email address of the student whose record should be updated.
        new_name: New student name. Leave empty to keep the current name.
        new_course: New course name. Leave empty to keep the current course.

    Returns:
        A message confirming the update, or explaining that no record
        was found or no update fields were supplied.
    """
    try:
        update_fields = {}

        if new_name.strip():
            update_fields["name"] = new_name.strip()

        if new_course.strip():
            update_fields["course"] = new_course.strip()

        if not update_fields:
            return "Please provide a new name or a new course to update."

        result = students_collection.update_one(
            {"email": email}, {"$set": update_fields}
        )

        if result.matched_count == 0:
            return f"No student found with email '{email}'."

        if result.modified_count == 0:
            return "Student was found, but the supplied values were unchanged."

        return f"Student updated successfully. Fields: {list(update_fields)}"

    except PyMongoError as error:
        return f"MongoDB error while updating student: {error}"


# DELETE tool
@function_tool
def delete_student(email: str) -> str:
    """
    Purpose:
        Delete one student document from MongoDB using the student's email.

    Args:
        email: Exact email address of the student to delete.

    Returns:
        A message confirming deletion, or explaining that the student
        was not found.
    """
    try:
        result = students_collection.delete_one({"email": email})

        if result.deleted_count == 0:
            return f"No student found with email '{email}'."

        return f"Student with email '{email}' deleted successfully."

    except PyMongoError as error:
        return f"MongoDB error while deleting student: {error}"


external_client = AsyncOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

mongodb_agent = Agent(
    name="MongoDB CRUD Assistant",
    instructions="""
You are an assistant that manages student records in MongoDB using tools.

Rules:
- Use the provided tools for database operations.
- Never claim that a database operation succeeded unless its tool confirms it.
- For reading, use get_students.
- For creating, collect the student's name, email, and course if missing.
- For updating, use the student's existing email and requested new values.
- Before deleting a record, ask the user for clear confirmation.
- Do not delete records based on vague or ambiguous requests.
- Explain tool results in simple, helpful language.
""",
    model=OpenAIChatCompletionsModel(
        model="gemini-3.5-flash-lite", openai_client=external_client
    ),
    tools=[create_student, get_students, update_student, delete_student],
)


if __name__ == "__main__":
    print("MongoDB CRUD Agent is ready!")
    print("Type 'exit' to stop.\n")
    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        result = Runner.run_sync(mongodb_agent, user_input)

        print("Agent:", result.final_output)

    mongo_client.close()