import os
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import gradio as gr
from openai import OpenAI

BASE = os.path.dirname(os.path.abspath(__file__))
NOTES_DIR = os.path.join(BASE, "sql_notes")
os.makedirs(NOTES_DIR, exist_ok=True)
DB = os.path.join(NOTES_DIR, "notes.db")

MODEL = "gemma4"
llm = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

MAX_TOOL_ROUNDS = 5
DATE_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%d")


@contextmanager
def db():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


with db() as conn:
    conn.execute("""
    CREATE TABLE IF NOT EXISTS thingstodo (
        id              INTEGER PRIMARY KEY,
        name            TEXT,
        scheduled       TEXT,
        task            TEXT NOT NULL,
        additional_info TEXT,
        due             TEXT,
        done            INTEGER NOT NULL DEFAULT 0 CHECK (done IN (0, 1))
    )
    """)


def check_date(value, field):
    if value is None:
        return
    for fmt in DATE_FORMATS:
        try:
            datetime.strptime(value, fmt)
            return
        except ValueError:
            pass
    raise ValueError(f"{field} must be 'YYYY-MM-DD HH:MM' or 'YYYY-MM-DD', got '{value}'")


def create_task(task, name=None, scheduled=None, additional_info=None, due=None, done=False):
    check_date(scheduled, "scheduled")
    check_date(due, "due")
    with db() as conn:
        cursor = conn.execute(
            """
            INSERT INTO thingstodo (name, scheduled, task, additional_info, due, done)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, scheduled, task, additional_info, due, done),
        )
        return cursor.lastrowid


def mark_task_as_done(task_id):
    with db() as conn:
        cursor = conn.execute("UPDATE thingstodo SET done = 1 WHERE id = ?", (task_id,))
        return cursor.rowcount > 0


def get_open_tasks():
    with db() as conn:
        return conn.execute(
            "SELECT * FROM thingstodo WHERE done = 0 ORDER BY due IS NULL, due"
        ).fetchall()


def get_done_tasks():
    with db() as conn:
        return conn.execute("SELECT * FROM thingstodo WHERE done = 1").fetchall()


def get_most_urgent_task():
    with db() as conn:
        return conn.execute(
            """
            SELECT * FROM thingstodo
            WHERE done = 0 AND due IS NOT NULL
            ORDER BY due
            LIMIT 1
            """
        ).fetchone()


def get_current_date():
    return datetime.now().strftime("%Y-%m-%d %H:%M (%A)")


def print_tasks(rows):
    for row in rows:
        status = "x" if row["done"] else " "
        print(f"[{status}] {row['id']}: {row['task']} (due: {row['due']})")


def no_params():
    return {"type": "object", "properties": {}, "required": [], "additionalProperties": False}


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_task",
            "description": "Create a new task in the user's to-do list.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Short description of what has to be done.",
                    },
                    "name": {
                        "type": "string",
                        "description": "Person the task belongs to, if mentioned.",
                    },
                    "scheduled": {
                        "type": "string",
                        "description": "When the user plans to do it. Format 'YYYY-MM-DD HH:MM' or 'YYYY-MM-DD'.",
                    },
                    "additional_info": {
                        "type": "string",
                        "description": "Any extra details or notes.",
                    },
                    "due": {
                        "type": "string",
                        "description": "Deadline. Format 'YYYY-MM-DD HH:MM' or 'YYYY-MM-DD'.",
                    },
                },
                "required": ["task"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_task_as_done",
            "description": "Mark a task as done. Needs the task id, so look it up with get_open_tasks first.",
            "parameters": {
                "type": "object",
                "properties": {
                    "task_id": {
                        "type": "integer",
                        "description": "The id of the task.",
                    },
                },
                "required": ["task_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_open_tasks",
            "description": "List all tasks that are not done yet, sorted by deadline.",
            "parameters": no_params(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_done_tasks",
            "description": "List all tasks that are already done.",
            "parameters": no_params(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_most_urgent_task",
            "description": "Get the open task with the earliest deadline.",
            "parameters": no_params(),
        },
    },
]

TOOL_FUNCTIONS = {
    "create_task": create_task,
    "mark_task_as_done": mark_task_as_done,
    "get_open_tasks": get_open_tasks,
    "get_done_tasks": get_done_tasks,
    "get_most_urgent_task": get_most_urgent_task,
}


def to_text(result):
    if isinstance(result, sqlite3.Row):
        result = dict(result)
    elif isinstance(result, list):
        result = [dict(row) if isinstance(row, sqlite3.Row) else row for row in result]
    return json.dumps(result, ensure_ascii=False)


def handle_tool_calls(message):
    results = []
    for call in message.tool_calls:
        name = call.function.name
        print(f"TOOL CALL: {name}({call.function.arguments})", flush=True)
        try:
            if name not in TOOL_FUNCTIONS:
                raise ValueError(f"Unknown tool '{name}'")
            args = json.loads(call.function.arguments or "{}")
            content = to_text(TOOL_FUNCTIONS[name](**args))
        except Exception as e:
            content = f"Error: {e}"
        results.append({"role": "tool", "tool_call_id": call.id, "content": content})
    return results


SYSTEM_PROMPT = """You are a to-do list assistant. You manage the user's tasks with the tools you have.
Current date and time: {now}
Always write dates as 'YYYY-MM-DD HH:MM' or 'YYYY-MM-DD'. Convert relative dates like 'tomorrow' yourself.
Never invent task ids. Look them up with get_open_tasks before marking a task as done.
Answer briefly, in the language the user writes in."""


def chat(message, history):
    system = {"role": "system", "content": SYSTEM_PROMPT.format(now=get_current_date())}
    history = [{"role": h["role"], "content": h["content"]} for h in history]
    messages = [system] + history + [{"role": "user", "content": message}]

    for _ in range(MAX_TOOL_ROUNDS):
        response = llm.chat.completions.create(model=MODEL, messages=messages, tools=TOOLS)
        reply = response.choices[0].message
        if not reply.tool_calls:
            return reply.content
        messages.append(reply)
        messages.extend(handle_tool_calls(reply))

    return "Abort. Waaay to many tool calls at once."


if __name__ == "__main__":
    gr.ChatInterface(fn=chat, type="messages", title="To-do Assistent").launch()
