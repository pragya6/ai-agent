---
title: CRM Agent
emoji: 🤖
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# CRM Agent

A stateful LangGraph agent that manages a small CRM, with a human-in-the-loop
approval gate on irreversible actions. Built to demonstrate production concerns
for LLM agents: human approval, error recovery, observability, and testing a
non-deterministic system.

## Try it

- **Search:** `search for Ada`
- **Create:** `create a lead for Grace Hopper, grace@navy.mil`
- **Delete (asks approval):** `delete the contact Ada` — the agent pauses and
  waits for you to reply `yes` or `no` before doing anything irreversible.

## Architecture

A Gradio chat UI talks over HTTP to a FastAPI backend, which wraps the LangGraph
agent. Both run in a single container: FastAPI on an internal port, Gradio on the
public one.

- **`crm_agent.py`** — the agent: tools, the call-model/execute-tools graph, a
  human-approval gate via `interrupt()` on sensitive tools, classified error
  recovery with retries, and a circuit breaker on iteration count. SQLite-backed
  via a checkpointer.
- **`api.py`** — FastAPI layer. `POST /chat` starts a turn; if the agent pauses
  for approval it returns a `thread_id` receipt. `POST /resume` continues that
  thread with the human's decision. `GET /health` for readiness.
- **`app.py`** — Gradio UI and the container entrypoint. Boots the backend in a
  background thread, waits for it to report healthy, then serves the UI.
- **`obs.py`** — structured JSON logging across the agent's decision path.
- **`tests/`** — the evaluation suite (see below).

## Testing a non-deterministic agent

The agent's output text is non-deterministic, so the suite asserts on
**invariants** (properties that must always hold, e.g. a bad email creates no
row) and **trajectory** (which tools were chosen, e.g. a search never triggers a
delete) rather than on exact output strings.

## Configuration

The agent uses Groq's `llama-3.3-70b-versatile`.

## Note on persistence

Interrupt/resume state is stored in SQLite on the container's local disk, which
is sufficient for a single live session. Because Spaces disk is ephemeral, a
restart between the `/chat` and `/resume` calls would lose a pending approval.
For production this would move to a durable checkpointer (e.g. a managed Postgres
backend) — a configuration change, not an architectural one.


# LIVE URL
https://pragya6-ai-agent.hf.space