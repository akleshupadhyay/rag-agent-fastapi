# app/rag/agent.py
"""The AGENT: an LLM that decides when to use tools, with per-session chat memory."""
import json

from app.config import settings
from app.rag.embedder import embed_query
from app.rag.generator import build_context, get_llm_client
from app.rag.vector_store import get_stats, search

import logging

logger = logging.getLogger(__name__)


AGENT_SYSTEM_PROMPT = """You are DocuMind, a friendly assistant for DocuMind Corp employees.

You have tools to look up company documents (policies, handbook, product FAQ).
Rules:
1. For ANY question about the company, its policies, products or documents, call search_documents first.
2. For greetings, thanks or small talk, reply directly without tools.
3. Answer company questions ONLY from tool results. If they don't contain the answer, say:
   "I don't know based on the provided documents."
4. Cite sources with their numbers, like [1]. Keep answers short and clear.
5. Use the conversation history to understand follow-up questions."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search the company documents for information relevant to a question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "A clear, self-contained search query."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List the names of all documents currently in the knowledge base.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def tool_search_documents(query: str, sources_used: list[dict]) -> str:
    chunks = search(embed_query(query), top_k=settings.TOP_K)
    if not chunks:
        return "No documents found."
    context = build_context(chunks, start=len(sources_used) + 1)
    sources_used.extend(chunks)
    return context


def tool_list_documents() -> str:
    sources = get_stats()["sources"]
    return ", ".join(sources) if sources else "No documents uploaded yet."


def run_tool(name: str, arguments_json: str, sources_used: list[dict]) -> str:
    """Run the tool the LLM asked for. The LLM sends arguments as a JSON string."""
    args = json.loads(arguments_json or "{}")
    logger.info("Tool call: %s(%s)", name, args)
    if name == "search_documents":
        return tool_search_documents(args.get("query", ""), sources_used)
    if name == "list_documents":
        return tool_list_documents()
    return f"Error: unknown tool '{name}'"

# session_id -> list of {"role": ..., "content": ...}
CHAT_SESSIONS: dict[str, list[dict]] = {}


def get_history(session_id: str) -> list[dict]:
    return CHAT_SESSIONS.get(session_id, [])


def save_turn(session_id: str, user_message: str, answer: str) -> None:
    history = CHAT_SESSIONS.setdefault(session_id, [])
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": answer})
    CHAT_SESSIONS[session_id] = history[-settings.MAX_HISTORY_MESSAGES:]  # keep only the latest

def run_agent(session_id: str, user_message: str) -> dict:
    messages = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        *get_history(session_id),
        {"role": "user", "content": user_message},
    ]
    tools_used: list[str] = []
    sources_used: list[dict] = []
    answer = "Sorry, I couldn't finish answering. Please try rephrasing your question."

    for _ in range(settings.MAX_AGENT_STEPS):
        response = get_llm_client().chat.completions.create(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        if not msg.tool_calls:          # no tool needed → this is the final answer
            answer = msg.content
            break
        
                # The model asked for tools: record its request in the conversation...
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in msg.tool_calls
            ],
        })
        # ...then run each tool and send back the results
        for call in msg.tool_calls:
            tools_used.append(call.function.name)
            result = run_tool(call.function.name, call.function.arguments, sources_used)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    save_turn(session_id, user_message, answer)
    return {"answer": answer, "tools_used": tools_used, "sources": sources_used}