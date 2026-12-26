import os
from typing import List
from datetime import datetime
from contextlib import asynccontextmanager
import asyncio

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import END, StateGraph
from langgraph.types import Overwrite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from finsight_rag.agent.models.workflow import HopPlan, RouteDecision
from finsight_rag.agent.models.state import State
from finsight_rag.agent.prompts.template import PromptTemplate
from finsight_rag.agent.utils import dedupe_docs, format_sources, get_langchain_tools
from finsight_rag.agent.checkpointer import resolve_checkpoint_db_path
from finsight_rag.llms.llm_service import get_chat_llm_from_cfg
from finsight_rag.logging_config import logger, query_preview
from finsight_rag.rag.rag_service import RAGService
from finsight_rag.vector_store.vector_store_wrapper import VectorStoreWrapper
from finsight_rag.mcp.client import FinSightMCPClient

from finsight_rag.agent.utils import extract_text_content

MAPPING_ROUTE_MODE_TO_NODE = {
    "single_hop_rag": "single_hop_rag",
    "multihop_rag": "plan_multihop_rag",
    "general": "general",
    "clarify": "clarify",
    "mcp_tools": "mcp_tools",
}

llm = get_chat_llm_from_cfg()
vector_store_wrapper = VectorStoreWrapper()
vector_store_retriever = vector_store_wrapper.get_retriever()

rag_service = RAGService(vector_store_retriever, llm)

mcp_client = FinSightMCPClient(os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8001"))

router_prompt_template = PromptTemplate("router.yaml")
general_prompt_template = PromptTemplate("general.yaml")
clarify_prompt_template = PromptTemplate("clarify.yaml")
plan_multihop_prompt_template = PromptTemplate("plan_multihop_rag.yaml")
notes_prompt_template = PromptTemplate("notes.yaml")
final_multihop_prompt_template = PromptTemplate("final_multihop_rag.yaml")


def format_chat_history(chat_history: List[BaseMessage] | None) -> str:
    """Format recent source-free messages for LLM prompts."""
    if not chat_history:
        return "No previous conversation."

    return (
        "\n".join(
            f"- {'user' if isinstance(message, HumanMessage) else 'assistant'}: {message.content}"
            for message in chat_history
        )
        or "No previous conversation."
    )


def to_chat_messages(messages: List[dict[str, str]] | None) -> List[BaseMessage]:
    """Convert UI messages into LangChain messages, excluding source markup."""
    result: List[BaseMessage] = []
    for message in messages or []:
        content = message.get("content", "")
        if message.get("role") == "user":
            result.append(HumanMessage(content=content))
        elif message.get("role") == "assistant":
            result.append(AIMessage(content=content))
    return result

def get_recent_history(state: State, max_messages: int = 6) -> List[BaseMessage]:
    """Return recent prior messages from persisted state (excluding current query)."""
    msgs = state.get("messages") or []
    # If the last message is a HumanMessage with the same content as the current query, exclude it from the recent history.
    if msgs and isinstance(msgs[-1], HumanMessage) and msgs[-1].content == state.get("query"):
        prior = msgs[:-1]
    else:
        prior = msgs
    return prior[-max_messages:]

def route_node(state: State) -> State:
    """
    Main routing node that decides which sub-node to invoke based on the current query and recent conversation history.
    """
    
    q = (state.get("query") or "").strip()
    recent_history = get_recent_history(state, max_messages=6)

    router_instructions = str(router_prompt_template)
    router_prompt = ChatPromptTemplate.from_messages([
        ("system", router_instructions),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "User query:\n{query}"),
    ])
    router_messages = router_prompt.format_messages(
        chat_history=recent_history or [],
        query=q,
    )

    decision_dict = llm.with_structured_output(
        RouteDecision, method="json_schema"
    ).invoke(router_messages)
    decision = RouteDecision.model_validate(decision_dict)
    logger.info(
        "route_node decision mode={} reason={} query={}",
        decision.mode,
        decision.reasoning,
        query_preview(q),
    )

    # Reset per-turn fields so previous turns in the same thread do not leak.
    out: State = {
        "route_mode": decision.mode,
        "route_reasoning": decision.reasoning,
        "hop": 0,
        "max_hops": state.get("max_hops", 3),
        "subquestion": "",
        "reasoning": "",
        "reasonings": Overwrite([]),
        "notes": Overwrite([]),
        "subquestions": Overwrite([]),
        "notes_src_docs": Overwrite([]),
        "last_docs": [],
        "answer": "",
        "sources": "",
        "done": False,
    }
    return out


def route_next(state: State) -> str:
    """Determine the next node to invoke based on the routing decision."""
    route_mode = state.get("route_mode")
    return MAPPING_ROUTE_MODE_TO_NODE[route_mode]


def general_node(state: State) -> State:
    """Handle general queries without retrieval or multi-hop reasoning."""
    q = state["query"]
    recent_history = get_recent_history(state, max_messages=6)
    answer = llm.invoke(
        str(general_prompt_template).format(
            chat_history=format_chat_history(recent_history),
            query=q,
        )
    ).content
    answer = extract_text_content(answer)  # Extract text if returned as a structured message
    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)],
        "done": True,
    }


def clarify_node(state: State) -> State:
    """Handle queries that require clarification before proceeding."""
    q = state["query"]
    recent_history = get_recent_history(state, max_messages=6)
    clarification = llm.invoke(
        str(clarify_prompt_template).format(
            chat_history=format_chat_history(recent_history),
            query=q,
        )
    ).content
    clarification = extract_text_content(clarification)  # Extract text if returned as a structured message
    return {
        "answer": clarification,
        "messages": [AIMessage(content=clarification)],
        "done": True,
    }


def single_hop_rag_node(state: State) -> State:
    """Handle single-hop RAG queries that require retrieval and reasoning."""
    recent_history = get_recent_history(state, max_messages=6)
    answer, sources_str = rag_service.answer(
        question=state["query"],
        chat_history=recent_history,
        return_docs=False,
    )
    return {
        "answer": answer,
        "sources": sources_str,
        "messages": [AIMessage(content=answer)],
        "done": True,
    }


def plan_multihop_rag_node(state: State) -> State:
    hop = state.get("hop", 0)
    max_hops = state.get("max_hops", 3)

    if hop >= max_hops:
        return {"done": True}

    notes = "\n".join(state.get("notes", []))
    previous_subquestions = "\n".join(state.get("subquestions", []))
    recent_history = get_recent_history(state, max_messages=6)
    plan_dict = llm.with_structured_output(HopPlan, method="json_schema").invoke(
        str(plan_multihop_prompt_template).format(
            previous_subquestions=previous_subquestions,
            chat_history=format_chat_history(recent_history),
            query=state["query"],
            notes=notes,
        )
    )
    plan = HopPlan.model_validate(plan_dict)

    if hop == 0:
        plan.done = False  # Always perform at least one retrieval hop.

    logger.info(
        "multihop plan hop={} done={} subquestion={} reasoning={} query={}",
        hop,
        plan.done,
        query_preview(plan.subquestion),
        query_preview(plan.reasoning),
        query_preview(state["query"]),
    )

    if plan.done:
        return {
            "done": True,
            "reasoning": plan.reasoning,
            "reasonings": [plan.reasoning],
        }

    return {
        "subquestion": plan.subquestion,
        "reasoning": plan.reasoning,
        "reasonings": [plan.reasoning],
        "hop": hop + 1,
    }


def retrieve_node(state: State) -> State:
    """Retrieve documents for current subquestion."""
    docs = rag_service.retrieve(state["subquestion"])
    return {"last_docs": docs}


def notes_node(state: State) -> State:
    """Extract factual evidence from retrieved documents for current subquestion."""
    docs = state.get("last_docs", [])
    top_docs = docs[:3]

    hop_sources = format_sources(top_docs)
    subquestion = state["subquestion"]
    summary = llm.invoke(
        str(notes_prompt_template).format(
            subquestion=subquestion,
            sources=hop_sources,
        )
    ).content
    
    summary = extract_text_content(summary).strip()  # Extract text if returned as a structured message

    new_notes = [summary] if summary and summary != "NONE" else []
    return {
        "notes": new_notes,
        "notes_src_docs": top_docs,
        "subquestions": [subquestion],
    }


def continue_or_end_multihop_rag(state: State) -> str:
    """Decide whether to continue multi-hop RAG or finish."""
    if state.get("done"):
        return "final_multihop_rag"
    return "retrieve"


def final_multihop_rag_node(state: State) -> State:
    """Compile all notes obtained with multi-hop RAG into final answer."""
    notes = state.get("notes", [])
    notes_src_docs = dedupe_docs(state.get("notes_src_docs", []))

    sources_txt = format_sources(notes_src_docs)
    joined_notes = "\n\n".join(notes)
    
    recent_history = get_recent_history(state, max_messages=6)

    answer = llm.invoke(
        str(final_multihop_prompt_template).format(
            query=state["query"],
            chat_history=format_chat_history(recent_history),
            notes=joined_notes,
        )
    ).content
    
    answer = extract_text_content(answer)  # Extract text if returned as a structured message

    return {
        "answer": answer,
        "sources": sources_txt,
        "messages": [AIMessage(content=answer)]
    }

async def _run_single_tool(tool_call: dict, query: str, step: int) -> ToolMessage:
    tool_name = tool_call["name"]
    arguments = tool_call.get("args", {})
    tool_call_id = tool_call["id"]

    logger.info(
        "mcp_tools_node step={} tool_call={} arguments={} query={} id={}",
        step,
        tool_name,
        arguments,
        query_preview(query),
        tool_call_id,
    )

    tool_result = await mcp_client.call_tool(tool_name, arguments)

    logger.info(
        "mcp_tools_node step={} tool_call={} result={} query={} id={}",
        step,
        tool_name,
        tool_result,
        query_preview(query),
        tool_call_id,
    )

    return ToolMessage(
        content=tool_result,
        tool_call_id=tool_call_id,
    )

async def mcp_tools_node(state: State) -> State:
    """Handle queries that require the use of MCP tools for information retrieval and analysis."""
    q = (state.get("query") or "").strip()
    recent_history = format_chat_history(get_recent_history(state, max_messages=6))
    available_tools = await get_langchain_tools(mcp_client)
    
    used_tools = set()
    max_steps = 4
    final_answer = ""
    
    prompt = (
        "You are a financial analysis assistant with access to MCP tools.\n"
        "Use the MCP tools when needed to fetch structured company metrics, "
        "compare companies, or run batch sentiment analysis to answer the user's current query.\n"
        "Once you have enough information, write a short, clear, "
        "helpful response in the same language as the user's question.\n\n"
        "If necessary, use the conversation history to understand the context of the user's query.\n\n"
        f"Conversation history:\n{recent_history}\n\n"
        f"Current user query:\n{q}\n\n"
    )

    llm_with_tools = llm.bind_tools(available_tools)            
    messages = [
        HumanMessage(content=prompt),
    ]

    for step in range(1, max_steps + 1):        
        response = llm_with_tools.invoke(messages)
        
        messages.append(response)
        
        if response.tool_calls is None or len(response.tool_calls) == 0:
            final_answer = extract_text_content(response.content).strip()
            break
        
        for tool_call in response.tool_calls:
            used_tools.add(tool_call["name"])

        tool_messages = await asyncio.gather(
            *[
                _run_single_tool(tool_call, q, step)
                for tool_call in response.tool_calls
            ]
        )
        messages.extend(tool_messages)
    
    if final_answer == "" and step == max_steps:
        final_answer = "I have reached the maximum number of steps and could not find a conclusive answer. Please refine your query or ask a more specific question."
            
    sources_txt = "FinSight RAG MCP tools: " + " ".join([tool for tool in used_tools])

    return {
        "answer": final_answer,
        "sources": sources_txt,
        "messages": [AIMessage(content=final_answer)],
        "done": True,
    }

g = StateGraph(State)

g.add_node("route", route_node)
g.add_node("general", general_node)
g.add_node("clarify", clarify_node)
g.add_node("single_hop_rag", single_hop_rag_node)
g.add_node("plan_multihop_rag", plan_multihop_rag_node)
g.add_node("retrieve", retrieve_node)
g.add_node("notes_rag", notes_node)
g.add_node("final_multihop_rag", final_multihop_rag_node)
g.add_node("mcp_tools", mcp_tools_node)

g.set_entry_point("route")
g.add_conditional_edges(
    "route",
    route_next,
    ["single_hop_rag", "plan_multihop_rag", "general", "clarify", "mcp_tools"],
)
g.add_conditional_edges(
    "plan_multihop_rag",
    continue_or_end_multihop_rag,
    ["retrieve", "final_multihop_rag"],
)
g.add_edge("retrieve", "notes_rag")
g.add_edge("notes_rag", "plan_multihop_rag")

g.add_edge("single_hop_rag", END)
g.add_edge("final_multihop_rag", END)
g.add_edge("general", END)
g.add_edge("clarify", END)
g.add_edge("mcp_tools", END)


@asynccontextmanager
async def create_agent_app(db_path: str | None = None):
    """Create and yield a compiled StateGraph with a SQLite checkpointer."""
    resolved_path = resolve_checkpoint_db_path(db_path)
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    # Opens a SQLite connection asynchronously using aiosqlite and yields the compiled graph with the checkpointer.
    async with AsyncSqliteSaver.from_conn_string(str(resolved_path)) as checkpointer:
        app = g.compile(checkpointer=checkpointer)
        yield app, checkpointer

async def invoke_agent(app, query: str, thread_id: str) -> State:
    """Invoke the compiled graph for a specific conversation `thread_id`."""
    try:
        config = {"configurable": {"thread_id": thread_id}}
        payload: State = {
            "query": query,
            "messages": [HumanMessage(content=query)],
        }
        return await app.ainvoke(payload, config=config)
    except Exception as e:
        print(f"Error occurred while invoking agent: {e}")
        raise

async def list_recent_threads(
    checkpointer: AsyncSqliteSaver, app, limit: int = 5
) -> list[dict[str, str]]:
    """Return the most recent conversation threads with a readable label."""
    async with checkpointer.conn.execute(
        """
        SELECT thread_id, MAX(checkpoint_id) AS last_checkpoint_id
        FROM checkpoints
        GROUP BY thread_id
        ORDER BY MAX(rowid) DESC
        LIMIT ?
        """,
        (limit,),
    ) as cursor:
        rows = await cursor.fetchall()

    threads: list[dict[str, str]] = []
    for thread_id, last_cp_id in rows:
        state_snap = await app.aget_state({"configurable": {"thread_id": thread_id}})
        values = state_snap.values if state_snap else {}
        msgs = values.get("messages") or []

        first_user_msg = next(
            (extract_text_content(m.content) for m in msgs if isinstance(m, HumanMessage)),
            "",
        )
        preview = (
            (first_user_msg[:45] + "…")
            if len(first_user_msg) > 45
            else (first_user_msg or "Empty chat")
        )

        tup = await checkpointer.aget_tuple(
            {"configurable": {"thread_id": thread_id, "checkpoint_id": last_cp_id}}
        )
        ts_str = tup.checkpoint.get("ts") if tup and tup.checkpoint else None
        if ts_str:
            dt_local = datetime.fromisoformat(ts_str).astimezone()
            ts_label = dt_local.strftime("%d/%m %H:%M")
        else:
            ts_label = "no date"

        threads.append(
            {
                "thread_id": thread_id,
                "label": f"[{ts_label}] {preview} ({thread_id[:8]})",
            }
        )

    return threads

async def load_thread_state(thread_id: str, app) -> dict:
    """Load persisted state values for an existing thread_id."""
    state_snap = await app.aget_state({"configurable": {"thread_id": thread_id}})
    return state_snap.values if state_snap and state_snap.values else {}