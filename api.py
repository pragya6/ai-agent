# FastAPI Backend
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langgraph.types import Command

# Bring SqliteSaver + graph with agent app
import crm_agent

@asynccontextmanager
async def lifespan(app: FastAPI):
  # Nothing to boot yet — agent initialises at import time
  crm_agent.init_db()
  mode = crm_agent.enable_wal()

  print("CRM Agent API starting up... journal mode", mode)
  yield
  print("CRM Agent API shutting down...")

app = FastAPI(title="CRM Agent API", lifespan=lifespan)

app.add_middleware(
  CORSMiddleware,
  allow_origins=["*"],
  allow_methods=["*"],
  allow_headers=["*"],
)

@app.get("/health")
def health():
  return {"status": "ok"}


class ChatRequest(BaseModel):
  message: str
  thread_id: str | None = None  # None = new conversation

@app.post("/chat")
def chat(req: ChatRequest):
  # New conversation gets a fresh thread_id
  thread_id = str(uuid.uuid4())
  config = {"configurable": {"thread_id": thread_id}}
  print("User's Message:", req.message)

  result = crm_agent.agent.invoke(
    {
      "messages": [{"role": "user", "content": req.message}],
      "retry_count": 0,
      "iteration_count": 0,
    },
    config=config,
  )
  print("Result: ", result)

  # Interrupt fired — agent is parked, waiting for approval
  if "__interrupt__" in result:
    interrupt_val = result["__interrupt__"][0].value
    return {
      "status": "pending_approval",
      "thread_id": thread_id,
      "pending_actions": interrupt_val["pending"],
      "prompt": interrupt_val["prompt"],
    }

  # Agent finished — pull the last AI message
  final = result["messages"][-1].content
  return {
    "status": "complete",
    "thread_id": thread_id,
    "answer": final,
  }


class ResumeRequest(BaseModel):
    thread_id: str
    decision: str  # "yes" / "no"

@app.post("/resume")
def resume(req: ResumeRequest):
  config = {"configurable": {"thread_id": req.thread_id}}
  
  result = crm_agent.agent.invoke(
    Command(resume=req.decision),
    config=config,
  )

  # Unlikely but safe — another interrupt in the same thread
  if "__interrupt__" in result:
    interrupt_val = result["__interrupt__"][0].value
    return {
      "status": "pending_approval",
      "thread_id": req.thread_id,
      "pending_actions": interrupt_val["pending"],
      "prompt": interrupt_val["prompt"],
    }

  final = result["messages"][-1].content
  return {
    "status": "complete",
    "thread_id": req.thread_id,
    "answer": final,
  }