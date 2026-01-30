"""api.py

FastAPI application exposing a single POST /chat endpoint that accepts a
user query JSON payload, forwards the query to the LangGraph workflow, and
returns a JSON response with the answered text.

Flow:
  1. Receive request (Pydantic request model).
  2. Validate and normalize input.
  3. Call the compiled LangGraph runner `run_graph` which performs
     classification + RAG or escalation.
  4. Return a structured JSON response with the `response` field.

Security note: this module does not read or store API keys. Configure
credentials (e.g., Google) in the runtime environment.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from graph import run_graph


app = FastAPI(title="TechGear Chatbot API", version="0.1")


class ChatRequest(BaseModel):
    """Request model for /chat endpoint.

    Fields:
      - query: The user's natural language question.
    """

    query: str = Field(..., description="User query string")


class ChatResponse(BaseModel):
    """Response model for /chat endpoint.

    Fields:
      - response: The text answer returned by the LangGraph workflow.
    """

    response: str = Field(..., description="Bot response string")


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    """POST /chat endpoint.

    1) Validates input via the `ChatRequest` model.
    2) Delegates to `run_graph` (LangGraph workflow) which classifies and
       either performs a RAG lookup or returns an escalation message.
    3) Returns the final response in the `ChatResponse` model.
    """

    query = payload.query.strip()

    if not query:
        # Return a 422-like response for empty queries.
        raise HTTPException(status_code=422, detail="Query must be a non-empty string")

    try:
        # `run_graph` is the compiled LangGraph runner from `graph.py`.
        # It returns a string response (either from RAG or the escalation node).
        result = run_graph(query)
    except Exception as e:  # pragma: no cover - surface runtime errors
        # Surface a 500 error to the client with a non-sensitive message.
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")

    return ChatResponse(response=result)


if __name__ == "__main__":
    # A quick run instruction: use `uvicorn api:app --reload` from the
    # project root to start the service. We don't start the server here to
    # keep the module import-safe for tests.
    print("Run the app with: uvicorn api:app --reload --host 127.0.0.1 --port 8000")
