def test_harness_boots_and_agent_runs(run, fresh_db, thread):
  result = run("search for Ada", thread)

  # Smoke-level invariant: real run came back populated, not an exception.
  assert "messages" in result
  assert len(result["messages"]) >= 2          # human in, something came back
  assert result["messages"][-1].content        # final message isn't empty