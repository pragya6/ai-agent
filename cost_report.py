"""Read structured agent logs (JSON lines), tally token cost per run, and
compare Groq's actual rate against a paid tier. Feeds off the black box from Concept #3."""
import json
import sys
from collections import defaultdict

# Verified June 2026, USD per 1M tokens.
RATES = {
  "groq-llama-3.3-70b": {"in": 0.59, "out": 0.79},   # your model
  "gpt-4o (paid ref)":  {"in": 5.00, "out": 15.00},  # proprietary comparison
}


def load_model_turns(path: str):
  """Yield only the model_turn events — the ones carrying token counts."""
  with open(path) as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      try:
        rec = json.loads(line)
      except json.JSONDecodeError:
        continue                       # skip non-JSON noise (e.g. stray prints)
      if rec.get("event") == "model_turn":
        yield rec


def cost(in_tokens: int, out_tokens: int, rate: dict) -> float:
  return in_tokens / 1_000_000 * rate["in"] + out_tokens / 1_000_000 * rate["out"]


def main(path: str):
  # Group turns by thread_id = one query = one "query instance".
  by_thread = defaultdict(lambda: {"in": 0, "out": 0, "turns": 0})
  for rec in load_model_turns(path):
    t = by_thread[rec.get("thread_id", "?")]
    t["in"]    += rec.get("input_tokens", 0)
    t["out"]   += rec.get("output_tokens", 0)
    t["turns"] += 1

  if not by_thread:
    print("No model_turn events found. Did you pipe logs to the file?")
    return

  print(f"\n{'thread_id':<14} {'turns':>5} {'in_tok':>8} {'out_tok':>8} " f"{'groq_$':>12} {'gpt4o_$':>12}")
  print("-" * 64)
  tot_in = tot_out = 0
  for tid, t in by_thread.items():
    g = cost(t["in"], t["out"], RATES["groq-llama-3.3-70b"])
    p = cost(t["in"], t["out"], RATES["gpt-4o (paid ref)"])
    tot_in += t["in"]; tot_out += t["out"]
    print(f"{tid[:13]:<14} {t['turns']:>5} {t['in']:>8} {t['out']:>8} "
      f"{g:>12.6f} {p:>12.6f}")

  print("-" * 64)
  gt = cost(tot_in, tot_out, RATES["groq-llama-3.3-70b"])
  pt = cost(tot_in, tot_out, RATES["gpt-4o (paid ref)"])
  print(f"{'TOTAL':<14} {'':>5} {tot_in:>8} {tot_out:>8} {gt:>12.6f} {pt:>12.6f}")
  print(f"\nGroq total: ${gt:.6f}   |   GPT-4o equiv: ${pt:.6f}   "
    f"|   {pt/gt:.1f}x more on paid tier" if gt else "")


if __name__ == "__main__":
  main(sys.argv[1] if len(sys.argv) > 1 else "agent.log")