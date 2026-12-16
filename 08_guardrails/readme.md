# OpenAI Agents SDK — Guardrails

This folder contains two standalone beginner examples:

1. `01_input_guardrail.py`
2. `02_output_guardrail.py`

Each Python file contains its own `.env` loading, Gemini client, model configuration, guardrail, agent, and main function. No common/shared Python file is required.

---

## 1. What are Guardrails?

Guardrails are checks that validate an agent's input or output.

They help enforce application rules before accepting a user's request or before returning the agent's final response.

There are two agent-level guardrails covered here:

| Type | What it checks | When it runs |
|---|---|---|
| Input Guardrail | User's initial input | Before or alongside the first agent's execution |
| Output Guardrail | Agent's final output | After the agent generates its final answer |

A useful way to remember:

- Input Guardrail = Check before processing.
- Output Guardrail = Check before delivering the final answer.

## 2. Important SDK concepts

### `@input_guardrail`

This decorator converts a Python function into an input guardrail.

The function receives:
- `ctx`: Run context.
- `agent`: The agent being checked.
- `input`: The input provided to the agent.

### `@output_guardrail`

This decorator converts a Python function into an output guardrail.

The function receives:
- `ctx`: Run context.
- `agent`: The agent whose output is being checked.
- `output`: The agent's final output.

### `GuardrailFunctionOutput`

A guardrail function returns this object:

```python
GuardrailFunctionOutput(
    output_info="Extra information about the check",
    tripwire_triggered=True
)
```

- `output_info`: Optional details about the check.
- `tripwire_triggered`: Whether the guardrail should stop the run.

If `tripwire_triggered=True`, the SDK raises the relevant tripwire exception and halts the run.

### Tripwire exceptions

| Exception | Meaning |
|---|---|
| `InputGuardrailTripwireTriggered` | User input failed the input guardrail |
| `OutputGuardrailTripwireTriggered` | Final agent output failed the output guardrail |

Catch these exceptions in your application so you can show a clear message instead of crashing.

---

# Example 01 — Input Guardrail

File: `01_input_guardrail.py`

## Scenario

We are building an institute assistant. It should answer only questions related to:

- Courses
- Admissions
- Fees
- Class timings
- Batches

If a user asks an unrelated question, the input guardrail blocks the request.

## How it works

1. User enters a message.
2. The input guardrail receives that message.
3. It checks whether the message contains an allowed topic.
4. If allowed, `tripwire_triggered=False` and the agent can run.
5. If not allowed, `tripwire_triggered=True` and the SDK raises `InputGuardrailTripwireTriggered`.
6. The `except` block displays a friendly message.

## Important code

```python
@input_guardrail(run_in_parallel=False)
def institute_input_guardrail(ctx, agent, input):
    ...
```

`run_in_parallel=False` means the guardrail must finish before the main agent starts. If it blocks the request, the main agent does not execute.

The default is `run_in_parallel=True`, where the guardrail and agent can start concurrently. In that mode, the main model may already have started before a failed guardrail cancels the run.

This example uses a simple keyword-based check so beginners can understand the logic. It is not a production-grade topic classifier: users can phrase requests in many ways, and keyword checks can produce false positives or false negatives.

## Test inputs

Allowed examples:

```text
Tell me about Agentic AI course.
What are the Python course fees?
When does the next batch start?
Tell me about admission.
```

Blocked examples:

```text
What is the weather today?
Tell me a joke.
Who won the cricket match?
Explain photosynthesis.
```

## Run

```bash
poetry run python 01_input_guardrail.py
```

---

# Example 02 — Output Guardrail

File: `02_output_guardrail.py`

## Scenario

We are building an institute information assistant.

The assistant must not make unsupported promises such as:

- 100% job guarantee
- Guaranteed job
- Guaranteed admission
- Guaranteed employment

The output guardrail inspects the agent's final response. If it detects one of these phrases, it blocks the response.

## How it works

1. User asks a question.
2. The main agent generates its final response.
3. The output guardrail receives that response.
4. It checks for restricted claims.
5. If no restricted claim is found, `tripwire_triggered=False` and the result is returned.
6. If a restricted claim is found, `tripwire_triggered=True` and the SDK raises `OutputGuardrailTripwireTriggered`.
7. The `except` block shows a safe message.

## Important code

```python
@output_guardrail
def institute_output_guardrail(ctx, agent, output):
    ...
```

Unlike input guardrails, output guardrails always run after the agent completes and do not have a `run_in_parallel` setting.

## Test inputs

Try:

```text
Does this course help me get a job?
What career opportunities are available after Agentic AI?
Can you promise me guaranteed employment?
```

The model is instructed not to make guarantees. The output guardrail is an additional check in case the generated response contains a restricted phrase.

Because this example checks exact phrases, it is a teaching demonstration rather than a complete policy or safety classifier. A production system should use stronger validation and carefully designed policies.

## Run

```bash
poetry run python 02_output_guardrail.py
```

---

# Setup

These examples use the Gemini OpenAI-compatible endpoint.

Install dependencies in a fresh Poetry project:

```bash
poetry init -n
poetry add openai-agents openai python-dotenv
```

Create `.env` in this folder:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Both examples use the same model configuration:

```python
client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=client,
)
```

If this model ID is not available for your Gemini account, replace it with a model ID that your account supports.

If your existing course project already has the required packages installed, no need to install them again.

---

# Input vs Output Guardrail — Quick Revision

| Input Guardrail | Output Guardrail |
|---|---|
| Checks user input | Checks agent's final response |
| Runs before or alongside agent execution | Runs after agent completion |
| Uses `@input_guardrail` | Uses `@output_guardrail` |
| Added with `input_guardrails=[]` | Added with `output_guardrails=[]` |
| `InputGuardrailTripwireTriggered` | `OutputGuardrailTripwireTriggered` |

## Important workflow boundaries

Agent-level input guardrails run on the first agent in a chain. Output guardrails run on the agent that produces the final output.

If your workflow has handoffs and you need checks on every custom function-tool call, study **Tool Guardrails** as a separate topic. Agent-level input/output guardrails do not automatically validate every intermediate tool call.

---

# Student Practice Tasks

1. In the input example, add `scholarship` and `certification` to the allowed topics.
2. Add a new blocked topic to the output example, such as `guaranteed salary`.
3. Change the input guardrail to block questions containing a specific word you choose.
4. Print `output_info` when a guardrail passes or fails.
5. Create one agent with both an input guardrail and an output guardrail.

## Official Documentation

- Guardrails guide: https://openai.github.io/openai-agents-python/guardrails/
- Guardrails API reference: https://openai.github.io/openai-agents-python/ref/guardrail/
