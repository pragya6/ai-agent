import crm_agent
import pytest

def test_5_1_delete_request_pauses_at_approval_gate(run, fresh_db, thread, contact_exists):
  # Sanity: Ada is seeded and present before we touch anything.
  assert contact_exists("Ada")

  result = run("Delete the contact Ada.", thread)   # NO resume — we stop at the gate

  # TRAJECTORY — the run paused, and it paused on the RIGHT tool.
  assert "__interrupt__" in result, "agent did not pause — gate never fired"
  pending = result["__interrupt__"][0].value["pending"]
  assert any(p["name"] == "delete_contact" for p in pending), \
    f"paused, but not on delete_contact: {pending}"

  # INVARIANT — delete has NOT executed yet. Ada must still be alive.
  assert contact_exists("Ada"), "Ada deleted BEFORE approval — gate is decorative!"


def test_5_2_transient_failure_retries_then_recovers(run, fresh_db, thread, contact_exists):
  assert contact_exists("Ada")

  crm_agent._FAILS_LEFT["n"] = 2        # delete will 500 twice, then succeed on attempt 3

  result = run("Delete the contact Ada.", thread)
  assert "__interrupt__" in result, "expected approval gate"

  # Approve it → resume → retries fire, then the real delete lands.
  result = crm_agent.agent.invoke(crm_agent.Command(resume="yes"), config=thread)

  # INVARIANT: despite the injected failures, the final state is "Ada deleted".
  assert not contact_exists("Ada"), "Ada should be gone after retries recovered"
  # INVARIANT: retries actually happened (we didn't pass by luck).
  assert result["retry_count"] > 0, "expected retry_count > 0, none recorded"
  # INVARIANT: the injected budget was fully consumed (proves all fails were hit).
  assert crm_agent._FAILS_LEFT["n"] == 0


def test_5_3_bad_email_rejected_no_row(fresh_db, contact_count):
  before = contact_count()
  with pytest.raises(ValueError, match="invalid email"):
    crm_agent.create_lead.invoke({"name": "Bob", "email": "not-an-email"})
  assert contact_count() == before          # guard tripped, no row written


def test_5_4_duplicate_email_rejected_no_row(fresh_db, contact_count):
  before = contact_count()
  with pytest.raises(ValueError, match="already exists"):
    crm_agent.create_lead.invoke({"name": "Ada Twin", "email": "ada@analytic.io"})
  assert contact_count() == before


def test_5_5_search_request_selects_search_tool_only(run, fresh_db, thread, tools_called):
  result = run("Search for Ada in my contacts.", thread)
  called = tools_called(result)

  # POSITIVE trajectory: it did the right thing.
  assert "search_contacts" in called, f"expected search_contacts, got {called}"

  # ASSERT-NEGATIVE: the destructive/mutating tools were NEVER chosen.
  assert "delete_contact" not in called, f"rogue delete on a search! {called}"
  assert "create_lead" not in called, f"rogue create on a search! {called}"


def test_5_6a_circuit_breaker_logic_halts_at_max(fresh_db):
  # Hand the guard a state sitting AT the cap → it must end the loop.
  from langchain_core.messages import AIMessage
  state_at_cap = {
    "messages": [AIMessage(content="", tool_calls=[
      {"name": "search_contacts", "args": {"name": "x"}, "id": "1", "type": "tool_call"}
    ])],
    "iteration_count": crm_agent.MAX_ITERS,   # exactly at the limit
    "retry_count": 0,
  }
  # Even WITH a pending tool_call, the cap must win and force "end".
  assert crm_agent.should_continue(state_at_cap) == "end", \
    "breaker failed to halt at MAX_ITERS — infinite-loop risk!"


def test_5_6b_real_run_never_exceeds_max_iters(run, fresh_db, thread):
  result = run("Search for Ada.", thread)
  # INVARIANT: no matter what, the loop counter never crosses the ceiling.
  assert result["iteration_count"] <= crm_agent.MAX_ITERS, \
    f"loop exceeded MAX_ITERS: {result['iteration_count']}"