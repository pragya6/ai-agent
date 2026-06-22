"""AI Agent Hub — CRM Agent. Stateful LangGraph agent with human approval on
irreversible actions and classified error recovery, backed by SQLite."""

import os
import re
import time
import sqlite3
import uuid
from typing import Annotated, TypedDict
from dotenv import load_dotenv

from langchain_core.tools import tool
from langchain_core.messages import ToolMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Command
from langchain_core.messages import SystemMessage
from obs import get_logger

load_dotenv()

log = get_logger()

DB_PATH = os.environ.get("CRM_DB", "crm.db")
CHECKPOINT_DB = os.environ.get("CHECKPOINT_DB", "checkpoints.db")
MAX_RETRIES = 3
MAX_ITERS = 8
SENSITIVE_TOOLS = {"delete_contact"}
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_FAILS_LEFT = {"n": int(os.environ.get("SIMULATE_FAILS", "0"))}


# Database
def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def enable_wal(db_path: str = DB_PATH) -> str:
    """Flip a SQLite file to WAL journal mode"""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        return conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    finally:
        conn.close()


def init_db():
    conn = get_conn()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS contacts (id INTEGER PRIMARY KEY, name TEXT, email TEXT);
        CREATE TABLE IF NOT EXISTS tasks    (id INTEGER PRIMARY KEY, owner TEXT, title TEXT, done INTEGER DEFAULT 0);
        """
    )
    if conn.execute("SELECT COUNT(*) FROM contacts").fetchone()[0] == 0:
        conn.executemany(
            "INSERT INTO contacts(name,email) VALUES (?,?)",
            [("Ada Lovelace", "ada@analytic.io"), ("Alan Turing", "alan@bombe.uk")],
        )
        conn.executemany(
            "INSERT INTO tasks(owner,title) VALUES (?,?)",
            [("Ada", "Follow up demo"), ("Ada", "Send pricing")],
        )
        conn.commit()
    conn.close()


# Errors: transient errors are retried; everything else is returned to the model.
class CRMServerError(Exception):
    pass


class ContactNotFound(Exception):
    pass


TRANSIENT_ERRORS = (CRMServerError, TimeoutError, ConnectionError)


# Tools
@tool
def search_contacts(name: str) -> str:
    """Search existing CRM contacts by name (partial match)."""
    conn = get_conn()
    rows = conn.execute("SELECT name,email FROM contacts WHERE name LIKE ?", (f"%{name}%",)).fetchall()
    conn.close()
    return "; ".join(f"{n} <{e}>" for n, e in rows) if rows else f"No contact matching '{name}'."


@tool
def create_lead(name: str, email: str) -> str:
    """Create a new contact in the CRM. Validates name and email; rejects duplicates."""
    name = (name or "").strip()
    email = (email or "").strip().lower()
    if not name:
        raise ValueError("name is required")
    if not _EMAIL_RE.match(email):
        raise ValueError(f"invalid email format: '{email}'")
    conn = get_conn()
    if conn.execute("SELECT 1 FROM contacts WHERE email=?", (email,)).fetchone():
        conn.close()
        raise ValueError(f"a contact with email '{email}' already exists")
    conn.execute("INSERT INTO contacts(name,email) VALUES (?,?)", (name, email))
    conn.commit()
    conn.close()
    return f"Lead created: {name} <{email}>"


@tool
def delete_contact(name: str) -> str:
    """Permanently delete a contact from the CRM. Irreversible; requires approval."""
    if _FAILS_LEFT["n"] > 0:
        _FAILS_LEFT["n"] -= 1
        raise CRMServerError("500 Internal Server Error from CRM")
    conn = get_conn()
    row = conn.execute("SELECT id FROM contacts WHERE name LIKE ?", (f"%{name}%",)).fetchone()
    if not row:
        conn.close()
        raise ContactNotFound(f"No contact matching '{name}'")
    conn.execute("DELETE FROM contacts WHERE id=?", (row[0],))
    conn.commit()
    conn.close()
    return f"Deleted contact matching '{name}'."


@tool
def list_tasks(owner: str) -> str:
    """List open (not-done) tasks for a given owner."""
    conn = get_conn()
    rows = conn.execute("SELECT title FROM tasks WHERE owner LIKE ? AND done=0", (f"%{owner}%",)).fetchall()
    conn.close()
    return f"Open tasks for {owner}: " + (", ".join(t for (t,) in rows) or "none")


TOOLS = [search_contacts, create_lead, delete_contact, list_tasks]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, max_retries=3)
llm_with_tools = llm.bind_tools(TOOLS)


# State. retry_count is a cumulative session metric; the per-call cap is enforced
# locally in execute_tools. iteration_count drives the loop circuit breaker.
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    retry_count: int
    iteration_count: int


SYSTEM_PROMPT = SystemMessage(content="""You are a CRM assistant. Follow these rules strictly:
- Only call tools that are EXPLICITLY requested by the user.
- DO NOT execute unnecessary tool calls.
- ONE tool per request unless the user asks for multiple things.
- NEVER chain extra tool calls the user didn't ask for.
- Wait for the user to ask before doing anything additional.""")

# Nodes
def call_model(state: AgentState, config: RunnableConfig):
    thread_id = config["configurable"].get("thread_id", "")
    messages = [SYSTEM_PROMPT] + state["messages"]
    response = llm_with_tools.invoke(messages)

    usage = response.usage_metadata or {}
    tools_chosen = [c["name"] for c in response.tool_calls] if response.tool_calls else []

    log.info("model_turn", extra={
        "thread_id": thread_id,
        "input_tokens":  usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens":  usage.get("total_tokens", 0),
        "tools_chosen":  tools_chosen,                       # for DECISION trajectory
        "iteration":     state.get("iteration_count", 0) + 1,
    })

    return {"messages": [response], "iteration_count": state.get("iteration_count", 0) + 1}


def execute_tools(state: AgentState, config: RunnableConfig):
    thread_id = config["configurable"].get("thread_id", "")
    last = state["messages"][-1]
    calls = last.tool_calls

    # Approval gate
    sensitive = [c for c in calls if c["name"] in SENSITIVE_TOOLS]
    approved = True
    if sensitive:
        decision = interrupt({
            "type": "approval_request",
            "pending": [{"name": c["name"], "args": c["args"]} for c in sensitive],
            "prompt": "Approve these irreversible actions? (yes/no)",
        })
        approved = str(decision).strip().lower() in ("yes", "y", "approve", "approved")
        log.info("approval_decision", extra={                       # approval beat
            "thread_id": thread_id,
            "tools": [c["name"] for c in sensitive],
            "approved": approved,
        })

    results = []
    total_retries = state.get("retry_count", 0)
    for call in calls:
        if call["name"] in SENSITIVE_TOOLS and not approved:
            results.append(ToolMessage(content=f"CANCELLED by human: {call['name']}.", tool_call_id=call["id"]))
            continue
        tool = TOOLS_BY_NAME[call["name"]]
        for attempt in range(MAX_RETRIES):
            t0 = time.perf_counter()                                # start clock
            try:
                output = tool.invoke(call["args"])
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                results.append(ToolMessage(content=str(output), tool_call_id=call["id"]))
                log.info("tool_call", extra={                       # success log
                    "thread_id": thread_id, "tool": call["name"],
                    "tool_args": call["args"], "latency_ms": latency_ms,
                    "attempt": attempt + 1, "status": "ok",
                })
                break
            except TRANSIENT_ERRORS as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                total_retries += 1
                log.warning("tool_call", extra={                    # retry track log
                    "thread_id": thread_id, "tool": call["name"],
                    "latency_ms": latency_ms, "attempt": attempt + 1,
                    "status": "transient_error", "error": str(e),
                })
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue
                results.append(ToolMessage(
                    content=f"'{call['name']}' failed after {MAX_RETRIES} attempts ({e}). Tell the user.",
                    tool_call_id=call["id"]))
            except Exception as e:
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                log.error("tool_call", extra={                      # permanent-error beat
                    "thread_id": thread_id, "tool": call["name"],
                    "latency_ms": latency_ms, "status": "error", "error": str(e),
                })
                results.append(ToolMessage(
                    content=f"'{call['name']}' error (do not retry unchanged): {e}", tool_call_id=call["id"]))
                break
    return {"messages": results, "retry_count": total_retries}


def after_tools(state: AgentState) -> str:
    """After executing tools, stop the turn if the human cancelled a sensitive action."""
    last = state["messages"][-1]
    if isinstance(last, ToolMessage) and last.content.startswith("CANCELLED by human"):
        return "end"
    return "continue"


def should_continue(state: AgentState) -> str:
    if state.get("iteration_count", 0) >= MAX_ITERS:
        return "end"
    return "continue" if state["messages"][-1].tool_calls else "end"


# Graph
builder = StateGraph(AgentState)
builder.add_node("call_model", call_model)
builder.add_node("execute_tools", execute_tools)
builder.add_edge(START, "call_model")
builder.add_conditional_edges("call_model", should_continue, {"continue": "execute_tools", "end": END})
builder.add_conditional_edges("execute_tools", after_tools, {"continue": "call_model", "end": END})

_checkpoint_conn = sqlite3.connect(CHECKPOINT_DB, check_same_thread=False)
_checkpoint_conn.execute("PRAGMA journal_mode=WAL") # Extra safety net, doesn't helps much because SQLiteSaver serializes requests
checkpointer = SqliteSaver(_checkpoint_conn)
checkpointer.setup()
agent = builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    init_db()
    enable_wal()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}

    def show(state):
        for m in state["messages"]:
            body = "<" + ", ".join(c["name"] for c in m.tool_calls) + ">" if getattr(m, "tool_calls", None) else m.content
            print(f"{type(m).__name__:14} | {body[:60]}")

    result = agent.invoke(
        {"messages": [HumanMessage("Delete the contact Ada.")], "retry_count": 0, "iteration_count": 0}, config=cfg
    )
    if "__interrupt__" in result:
        print("Approval required:", result["__interrupt__"][0].value["pending"])
        result = agent.invoke(Command(resume=input("Approve? (yes/no): ").strip()), config=cfg)

    print("\n=== trace ===")
    show(result)
    conn = get_conn()
    print("\nContacts now in DB:", conn.execute("SELECT name FROM contacts").fetchall())
    conn.close()
    print(f"Total retries: {result.get('retry_count', 0)}")
