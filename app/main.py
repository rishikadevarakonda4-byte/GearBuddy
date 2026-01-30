from fastapi import FastAPI, HTTPException
from .config import settings

app = FastAPI()

@app.get("/")
def read_root():
    return {"ok": True}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/call-gemini")
def call_gemini():
    """
    Example endpoint that demonstrates safe access to the Gemini API key from env vars.
    This does NOT call Gemini — replace the placeholder with your client implementation.
    """
    api_key = settings.gemini_api_key
    if not api_key:
        raise HTTPException(status_code=500, detail="Gemini API key not configured. Set GEMINI_API_KEY in the environment.")

    # Placeholder: initialize your Gemini client here using `api_key` (do not log it)
    # e.g. client = GeminiClient(api_key=api_key)
    # resp = client.some_call(...)

    return {"status": "ready", "note": "API key loaded from environment; not shown"}
