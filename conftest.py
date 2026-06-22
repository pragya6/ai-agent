import os
import uuid
import tempfile

# --- MUST run before importing crm_agent (DB paths are read at import time) ---
_tmp = tempfile.gettempdir()  # cross-platform: /tmp on Linux, C:\Users\...\Temp on Windows
os.environ["CRM_DB"] = os.path.join(_tmp, "test_crm.db")
os.environ["CHECKPOINT_DB"] = os.path.join(_tmp, "test_checkpoints.db")

import pytest
import crm_agent  # noqa: E402  (import AFTER env is set — intentional)
from langchain_core.messages import HumanMessage


@pytest.fixture
def agent():
  """The real compiled graph — we test production, not a copy."""
  return crm_agent.agent


@pytest.fixture
def fresh_db(monkeypatch, tmp_path):
  """Each test starts from the seeded Ada/Alan baseline, fully isolated + auto-cleaned."""
  db_file = tmp_path / "crm.db"
  monkeypatch.setattr(crm_agent, "DB_PATH", str(db_file))  # get_conn() reads this live
  crm_agent.init_db()
  return str(db_file)


@pytest.fixture
def thread():
  """Fresh thread_id per test → no stale interrupt state replays (S1 bug #2)."""
  return {"configurable": {"thread_id": str(uuid.uuid4())}}


@pytest.fixture
def run(agent):
  """Returns a callable: run('search for Ada', thread) -> final state."""
  def _run(text, thread):
    return agent.invoke(
      {"messages": [HumanMessage(text)], "retry_count": 0, "iteration_count": 0},
      config=thread,
    )
  return _run


@pytest.fixture
def contact_exists():
  """Check the live (monkeypatched) CRM DB for a contact by name (partial match)."""
  def _check(name):
    conn = crm_agent.get_conn()          # reads the monkeypatched DB_PATH live
    try:
      row = conn.execute(
          "SELECT 1 FROM contacts WHERE name LIKE ?", (f"%{name}%",)
      ).fetchone()
      return row is not None
    finally:
      conn.close()
  return _check


@pytest.fixture
def contact_count():
  """Total rows in the live CRM DB — for 'no row created' invariants."""
  def _count():
    conn = crm_agent.get_conn()
    try:
      return conn.execute("SELECT COUNT(*) FROM contacts").fetchone()[0]
    finally:
      conn.close()
  return _count


@pytest.fixture
def tools_called():
  """Extract the full set of tool names the LLM chose across a run's trajectory."""
  def _extract(result):
    names = []
    for m in result["messages"]:
      for call in getattr(m, "tool_calls", None) or []:
        names.append(call["name"])
    return names
  return _extract