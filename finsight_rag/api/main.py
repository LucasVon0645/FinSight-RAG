import asyncio
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Query

from finsight_rag.api.models.chat import (
    ChatRequest,
    ChatResponse,
    ChatSummary,
    ChatListResponse,
    ChatMessagesResponse,
    ChatMessage,
)
from finsight_rag.agent.agent import create_agent_app, invoke_agent, list_recent_threads, load_thread_state

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize the agent app and checkpointer, and store them in the FastAPI app state.
    This context manager is used to manage the lifespan of the FastAPI application.
    Only one instance of the agent app and checkpointer is created and shared across all requests.
    """
    async with create_agent_app() as (agent_app, checkpointer):
        app.state.agent_app = agent_app
        app.state.checkpointer = checkpointer
        app.state.thread_locks = defaultdict(asyncio.Lock) # Create a lock for each thread_id to ensure thread-safe operations
        yield


app = FastAPI(title="FinSight-RAG API", version="1.0.0", lifespan=lifespan)

@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: Request, chat_request: ChatRequest):
    """Handle chat requests and return the agent's response."""
    chat_id = chat_request.chat_id
    query = chat_request.query

    if chat_id is None:
        # Generate a new chat_id if not provided
        chat_id = str(uuid.uuid4())

    if query.strip() == "":
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if len(query) > 6000:  # Arbitrary limit for query length
        raise HTTPException(status_code=400, detail="Query is too long (max 6000 characters)")

    agent_app = request.app.state.agent_app
    lock = request.app.state.thread_locks[chat_id]

    try:
        async with lock:
            # Only one request per chat_id can be processed at a time to ensure thread safety
            output = await invoke_agent(agent_app, query, chat_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail="Agent execution failed") from e

    answer = output.get("answer", "")
    sources = output.get("sources", "")
    artifacts = output.get("artifacts", [])
    debug_info = {"route_mode": output.get("route_mode", "unknown"), "agent_state": output}

    return ChatResponse(
        chat_id=chat_id,
        answer=answer,
        debug=debug_info,
        sources=sources,
        artifacts=artifacts
    )


@app.get("/chats", response_model=ChatListResponse)  # prefix="/chats"
async def list_chats(
    request: Request,
    limit: int = Query(default=5, ge=1, le=50),
) -> ChatListResponse:
    """List recent chat threads with their labels and IDs."""
    agent_app = request.app.state.agent_app
    checkpointer = request.app.state.checkpointer
    recent = await list_recent_threads(checkpointer, agent_app, limit=limit)
    chats = [
        ChatSummary(chat_id=item["thread_id"], label=item["label"])
        for item in recent
    ]
    return ChatListResponse(
        chats=chats,
        default_chat_id=chats[0].chat_id if chats else None,
    )

@app.get("/chats/{chat_id}/messages", response_model=ChatMessagesResponse)
async def get_chat_messages(chat_id: str, request: Request) -> ChatMessagesResponse:
    """Retrieve messages for a specific chat thread."""
    agent_app = request.app.state.agent_app
    persisted_state = await load_thread_state(chat_id, agent_app)

    if not persisted_state:
        raise HTTPException(status_code=404, detail="Chat not found")

    raw_messages = persisted_state.get("messages", [])
    
    messages: list[ChatMessage] = []
    for msg in raw_messages:
        msg_type = getattr(msg, "type", None)
        content = getattr(msg, "content", "")
        if msg_type == "human" and isinstance(content, str):
            messages.append(ChatMessage(role="user", content=content))
        elif msg_type == "ai" and isinstance(content, str) and content.strip():
            messages.append(ChatMessage(role="assistant", content=content))

    return ChatMessagesResponse(chat_id=chat_id, messages=messages)