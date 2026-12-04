"""POST /api/chat. The xAI key stays in the environment.

    .venv\\Scripts\\python -m uvicorn chat.app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel, Field

from chat.tools import TOOLS, run_tool

SYSTEM_PROMPT = (
    "You answer questions about the saved Intel model runs. "
    "Call a tool before you state a price, a probability, a date, or a holdout score. "
    "Use only figures the tool returned. If a tool returns an error, say the file is missing. "
    "The LSTM call is a small average-day forecast. The earnings calendar says when to stand down, "
    "not which way the gap goes. The options rank is one snapshot."
)

MAX_ROUNDS = 4
MAX_MESSAGES = 20
MAX_CONTENT = 8000

app = FastAPI(title="Intel model chat")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.environ.get(
            "CORS_ORIGINS",
            "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ],
    allow_methods=["POST", "GET"],
    allow_headers=["Content-Type"],
)


class ChatMessage(BaseModel):
    role: str
    content: str = Field(max_length=MAX_CONTENT)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)


def prepare_messages(messages: list[ChatMessage]) -> list[dict]:
    """Keep user and assistant turns. The server owns the system prompt."""
    cleaned = [
        {"role": message.role, "content": message.content}
        for message in messages
        if message.role in {"user", "assistant"} and message.content.strip()
    ]
    if not cleaned or cleaned[-1]["role"] != "user":
        raise HTTPException(status_code=400, detail="The last message must be from the user.")
    return [{"role": "system", "content": SYSTEM_PROMPT}, *cleaned]


def _client() -> OpenAI:
    key = os.environ.get("XAI_API_KEY", "").strip()
    if not key:
        raise HTTPException(status_code=503, detail="XAI_API_KEY is not set.")
    return OpenAI(api_key=key, base_url=os.environ.get("XAI_BASE_URL", "https://api.x.ai/v1"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/chat")
def chat(body: ChatRequest) -> dict:
    client = _client()
    model = os.environ.get("XAI_MODEL", "grok-4.7")
    messages: list = prepare_messages(body.messages)
    reply = ""
    for _ in range(MAX_ROUNDS):
        completion = client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        choice = completion.choices[0].message
        tool_calls = choice.tool_calls or []
        if not tool_calls:
            reply = choice.content or ""
            break
        messages.append(choice)
        for call in tool_calls:
            print(f"tool {call.function.name}", flush=True)
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": run_tool(call.function.name, arguments),
                }
            )
    else:
        reply = "The tool round ended before a final answer."
    return {"reply": reply}
