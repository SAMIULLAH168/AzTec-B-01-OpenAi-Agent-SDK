# OpenAI Agents SDK — Tracing Examples

This folder contains two beginner-friendly examples to understand **Tracing** in the OpenAI Agents SDK.

## Folder Structure

```text
03-tracing/
│
├── 01_openai_tracing.py
├── 02_local_tracing.py
└── readme.md
```

---

## 1. What is Tracing?

Tracing means recording what happens while an AI agent is working.

When an agent receives a query, multiple operations may happen:

1. The user sends a message.
2. The agent processes the message.
3. The model generates a response.
4. The agent may call a function tool.
5. The tool returns its result.
6. The agent creates the final response.

Tracing helps us inspect these operations and understand what happened during an agent run.

**Simple example:** Imagine a student asks, "Tell me about the Agentic AI course."

The agent may call `get_course_details()` before responding. Tracing helps us inspect the agent run and its tool call.

## 2. Trace vs Span

### Trace

A **Trace** represents the complete workflow or operation.

Example:

```text
Student Course Support
```

One trace can contain multiple spans.

### Span

A **Span** represents one individual operation inside a trace.

For example:

```text
Trace: Student Course Support
│
├── Agent execution
├── Model generation
├── Function tool call
└── Final model response
```

Think of it this way:

- Trace = Complete task
- Span = One step inside that task

The SDK automatically creates spans for common operations such as agent runs, model generations, function tool calls, and handoffs.

---

# Example 01 — OpenAI Dashboard Tracing

File: `01_openai_tracing.py`

## What will you learn?

- Built-in tracing in the Agents SDK.
- Creating a named trace with `trace()`.
- Understanding `workflow_name`, `group_id`, and `metadata`.
- Viewing traces in the OpenAI Traces dashboard.
- Using `flush_traces()` to request immediate export of buffered traces.

## Important: Two different API keys

This example uses Gemini as the model provider, so it needs:

- `GEMINI_API_KEY` — sends model requests to Gemini.
- `OPENAI_API_KEY` — optional for running the agent, but needed to export traces to the OpenAI Traces dashboard.

These keys do different jobs. A Gemini key does not authenticate trace export to the OpenAI dashboard.

Create a `.env` file in this folder:

```env
GEMINI_API_KEY=your_gemini_api_key
OPENAI_API_KEY=your_openai_api_key
```

If you only have a Gemini key, the agent can still run. The code will display a message that dashboard export is not configured.

## How does the code work?

### Step 1 — Configure the model

The code creates an `AsyncOpenAI` client using Gemini's OpenAI-compatible endpoint and passes it to `OpenAIChatCompletionsModel`.

### Step 2 — Create a tool

`get_course_details()` returns information about a course. When the agent uses this function, the SDK records a function-tool span.

### Step 3 — Create a trace

```python
with trace(
    workflow_name="Student Course Support",
    group_id="student-course-support-demo",
    metadata={"application": "course-information"},
):
    result = Runner.run_sync(course_agent, user_query)
```

- `workflow_name`: Human-readable name of the workflow.
- `group_id`: Connects related traces, such as runs belonging to the same conversation or process.
- `metadata`: Extra information that helps identify or filter a trace.

The `with` block automatically starts and finishes the trace, including when an exception exits the block.

### Step 4 — Flush traces

```python
flush_traces()
```

The SDK normally exports traces in the background. `flush_traces()` asks it to send buffered trace data immediately after the trace has finished. It does not guarantee that a failed export will succeed.

## How to run

From this folder:

```bash
poetry run python 01_openai_tracing.py
```

Try these queries:

```text
Tell me about the Agentic AI course.
What will I learn in Python?
Explain the Web Development course.
```

## Where can students see traces?

Open the OpenAI Platform Traces dashboard:

https://platform.openai.com/traces

Select the relevant trace to inspect its workflow and spans.

---

# Example 02 — Local Tracing

File: `02_local_tracing.py`

## What will you learn?

- What a custom tracing processor is.
- How to receive trace and span lifecycle events.
- How to save tracing events to a local JSON Lines file.
- How to trace an agent without sending trace data to the OpenAI dashboard.

This example does not require `OPENAI_API_KEY`.

## What is a tracing processor?

A tracing processor receives notifications when traces and spans start or finish.

In this example, we create our own class:

```python
class LocalJSONTraceProcessor(TracingProcessor):
    ...
```

The class implements these methods:

| Method | Purpose |
|---|---|
| `on_trace_start()` | Called when a trace starts |
| `on_trace_end()` | Called when a trace finishes |
| `on_span_start()` | Called when a span starts |
| `on_span_end()` | Called when a span finishes |
| `shutdown()` | Cleanup when the processor shuts down |
| `force_flush()` | Process any pending events |

## How do we register our processor?

```python
local_processor = LocalJSONTraceProcessor()
set_trace_processors([local_processor])
```

`set_trace_processors()` replaces the SDK's existing processor list with the processor we provide.

That is why this example writes events locally instead of exporting them to the OpenAI dashboard.

**Important:** `add_trace_processor()` would add another processor while keeping the default processor. We use `set_trace_processors()` here because the goal is local-only tracing.

## Where are events saved?

After running the script, a file named `local_traces.jsonl` is created in the current working directory.

JSON Lines means each line is a separate JSON object.

Example event:

```json
{"event":"trace_started","trace_id":"trace_example","trace_name":"Local Student Lookup"}
{"event":"span_started","trace_id":"trace_example","span_id":"span_example","span_type":"agent"}
{"event":"span_finished","trace_id":"trace_example","span_id":"span_example","span_type":"agent"}
{"event":"trace_finished","trace_id":"trace_example","trace_name":"Local Student Lookup"}
```

The actual IDs and span types are generated by the SDK.

For this beginner example, the processor saves event names, IDs, span types, and timestamps. It deliberately does not save prompts, model responses, or tool arguments. This is a useful privacy-conscious starting point; production logging should always follow an explicit data-retention and redaction policy.

## How to run

```bash
poetry run python 02_local_tracing.py
```

Try these queries:

```text
Find Ali.
Show Ahmed's student record.
Find Sara and tell me her course.
```

After a query, open `local_traces.jsonl` to inspect the recorded events.

---

# Setup Guide

These examples use the same Python packages and Gemini model configuration as the course examples.

If you are creating a fresh Poetry project, run:

```bash
poetry init -n
poetry add openai-agents openai python-dotenv
```

Add your Gemini key to `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key
```

For Example 01 dashboard export, also add:

```env
OPENAI_API_KEY=your_openai_api_key
```

Run the scripts:

```bash
poetry run python 01_openai_tracing.py
poetry run python 02_local_tracing.py
```

If your existing course project already has these dependencies installed, you do not need to install them again.

---

# Common Questions

### 1. Is tracing enabled automatically?

Yes. The Agents SDK has built-in tracing enabled by default in its normal server-side workflow. The first example adds a meaningful workflow name and metadata.

### 2. Does tracing change the agent's answer?

No. Tracing records the operations performed during the run. It is for debugging, monitoring, and understanding the workflow.

### 3. Why does the SDK show `OPENAI_API_KEY is not set, skipping trace export` when I use Gemini?

Because the Gemini key authenticates model requests, while the default OpenAI trace exporter needs an OpenAI API key to send traces to the OpenAI dashboard.

Use `OPENAI_API_KEY` for dashboard export, or use the local processor example if you only want local event logging.

### 4. Are local traces the same as dashboard traces?

Not in these examples.

- Example 01 uses the SDK's default tracing processor to export trace data to the OpenAI dashboard.
- Example 02 replaces the default processor with a custom processor that writes a limited set of events to a local file.

### 5. Can traces contain private information?

They can. Depending on configuration and span type, trace data may include model inputs/outputs and tool inputs/outputs. Avoid logging passwords, API keys, private student records, or other sensitive data. Review the SDK's sensitive-data settings before using tracing in production.

---

# Student Practice Tasks

1. Add a new function tool named `get_all_students()` to the local tracing example. Run the agent and inspect the new trace events.
2. Change the trace name from `Local Student Lookup` to `Student Management Workflow`.
3. Add a `group_id` to both examples and explain why multiple traces may share the same group ID.
4. Run the same query twice and compare the trace IDs. Are they the same or different?
5. Add a custom span using `custom_span()` inside a trace and observe the additional span event.

## Official Documentation

- Tracing guide: https://openai.github.io/openai-agents-python/tracing/
- Tracing API reference: https://openai.github.io/openai-agents-python/ref/tracing/
- Tracing processor interface: https://openai.github.io/openai-agents-python/ref/tracing/processor_interface/