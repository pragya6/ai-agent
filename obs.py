"""Observability: one structured JSON logger for the whole app.
Each log call emits one machine-parseable line — human-readable AND summable."""
import json
import logging
import sys


class JsonFormatter(logging.Formatter):
  """Render each log record as a single JSON line. Anything passed via
  `extra={...}` on the log call gets merged into the JSON object."""
  # Standard LogRecord attributes we DON'T want duplicated in our payload.
  _RESERVED = set(logging.makeLogRecord({}).__dict__.keys()) | {"message", "asctime"}

  def format(self, record: logging.LogRecord) -> str:
    payload = {
      "ts": self.formatTime(record),
      "level": record.levelname,
      "event": record.getMessage(),
    }
    # Merge any structured fields the caller attached via extra=...
    for key, val in record.__dict__.items():
      if key not in self._RESERVED:
        payload[key] = val
    return json.dumps(payload, default=str)


def get_logger(name: str = "crm_agent") -> logging.Logger:
  log = logging.getLogger(name)
  if log.handlers:          # idempotent — don't stack handlers on re-import
    return log
  log.setLevel(logging.INFO)
  handler = logging.StreamHandler(sys.stdout)   # destination = stdout for now;
  handler.setFormatter(JsonFormatter())          # swappable later w/o touching log calls
  log.addHandler(handler)
  log.propagate = False
  return log