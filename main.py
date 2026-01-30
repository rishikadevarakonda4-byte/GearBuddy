"""main.py

Application entry point for the TechGear Chatbot.

Usage:
    python main.py

This module imports the FastAPI `app` from `api.py` and starts Uvicorn.
Keep keys and credentials out of source code; configure them in the environment.
"""

from __future__ import annotations

import uvicorn

# Import the FastAPI app defined in `api.py`.
# This keeps the application definition separate from the runner so the app
# can be imported in tests without starting the server.
from api import app


def run() -> None:
    """Run the Uvicorn server for local development.

    We set `reload=True` for developer convenience. For production use a
    proper ASGI server/process manager and set `reload=False`.
    """

    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    # When run as `python main.py` this starts the server.
    print("Starting TechGear Chatbot API on http://127.0.0.1:8000")
    run()
