from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from finsight_rag.llms.llm_service import get_chat_llm_from_cfg
from finsight_rag.vector_store.vector_store_wrapper import VectorStoreWrapper
from finsight_rag.rag.rag_service import RAGService
from finsight_rag.agent.utils import dedupe_docs, format_sources
from finsight_rag.agent.prompts.template import PromptTemplate
from finsight_rag.agent.models.workflow import HopPlan, RouteDecision, RouteModeType
from finsight_rag.logging_config import logger, query_preview

MAPPING_ROUTE_MODE_TO_NODE = {
    "single_hop_rag": "single_hop_rag",
    "multihop_rag": "plan_multihop_rag",
    "general": "general",
    "clarify": "clarify",
}

llm = get_chat_llm_from_cfg()
vector_store_wrapper = VectorStoreWrapper()  # load or create your Chroma vector store here
vector_store_retriever = vector_store_wrapper.get_retriever()

rag_service = RAGService(vector_store_retriever, llm)
router_prompt_template = PromptTemplate("router.yaml")
general_prompt_template = PromptTemplate("general.yaml")
clarify_prompt_template = PromptTemplate("clarify.yaml")
plan_multihop_prompt_template = PromptTemplate("plan_multihop_rag.yaml")
notes_prompt_template = PromptTemplate("notes.yaml")
final_multihop_prompt_template = PromptTemplate("final_multihop_rag.yaml")

# --- State ---
class State(TypedDict, total=False):
    query: str  # user question
    chat_history: List[BaseMessage]  # recent messages without sources
    done: bool  # whether finished retrieving/answering
    route_mode: RouteModeType
    route_reason: str
    route_reasoning: str  # router's decision rationale
    # multi-hop
    hop: int
    max_hops: int
    subquestion: str  # current subquestion to retrieve on
    reasoning: str  # why the next hop is needed or why planning is complete
    reasonings: List[str]  # rationale for each multi-hop planning decision
    notes: List[str]  # accumulated notes
    subquestions: List[str] # all subquestions asked
    answer: str
    sources: str
    last_docs: List[Document]
    notes_src_docs: List[Document]


def format_chat_history(chat_history: List[BaseMessage] | None) -> str:
    """Format recent source-free messages for LLM prompts."""
    if not chat_history:
        return "No previous conversation."

    return "\n".join(
        f"- {'user' if isinstance(message, HumanMessage) else 'assistant'}: {message.content}"
        for message in chat_history
    ) or "No previous conversation."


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


def route_node(state: State) -> State:
    q = (state.get("query") or "").strip()

    router_instructions = str(router_prompt_template)

    router_prompt = ChatPromptTemplate.from_messages([
        ("system", router_instructions),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "User query:\n{query}"),
    ])
    router_messages = router_prompt.format_messages(
        chat_history=state.get("chat_history") or [],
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

    out: State = {
        "route_mode": decision.mode,
        "route_reason": decision.reasoning,
        "route_reasoning": decision.reasoning,
    }

    # Robust default init for multihop to prevent state leakage if state dict is reused.
    if decision.mode == "multihop_rag":
        out.update(
            {
                "hop": 0,
                "max_hops": state.get("max_hops", 3),
                "reasoning": "",
                "reasonings": [],
                "notes": [],
                "notes_src_docs": [],
                "last_docs": [],
                "done": False,
            }
        )

    return out


def route_next(state: State) -> str:
    route_mode = state.get("route_mode")
    return MAPPING_ROUTE_MODE_TO_NODE[route_mode]


def general_node(state: State) -> State:
    q = state["query"]

    answer = llm.invoke(str(general_prompt_template).format(
        chat_history=format_chat_history(state.get("chat_history")),
        query=q,
    )).content

    return {
        "answer": answer,
        "done": True,
    }


def clarify_node(state: State) -> State:
    q = state["query"]

    clarification = llm.invoke(str(clarify_prompt_template).format(
        chat_history=format_chat_history(state.get("chat_history")),
        query=q,
    )).content

    return {
        "answer": clarification,
        "done": True,
    }


def single_hop_rag_node(state: State) -> State:
    answer, sources_str = rag_service.answer(
        question=state["query"],
        chat_history=state.get("chat_history"),
        return_docs=False,
    )
    return {
        **state,
        "answer": answer,
        "sources": sources_str,
        "done": True,
    }


# --- Plan next hop ---
def plan_multihop_rag_node(state: State) -> State:
    hop = state.get("hop", 0)
    max_hops = state.get("max_hops", 3)

    if hop >= max_hops:
        return {"done": True}

    notes = "\n".join(state.get("notes", []))
    previous_subquestions = "\n".join(state.get("subquestions", []))
    plan_dict = llm.with_structured_output(HopPlan, method="json_schema").invoke(
        str(plan_multihop_prompt_template).format(
            previous_subquestions=previous_subquestions,
            chat_history=format_chat_history(state.get("chat_history")),
            query=state["query"],
            notes=notes,
        )
    )
    plan = HopPlan.model_validate(plan_dict)

    if hop == 0:
        plan.done = False  # always do at least one hop

    logger.info(
        "multihop plan hop={} done={} subquestion={} reasoning={} query={}",
        hop,
        plan.done,
        query_preview(plan.subquestion),
        query_preview(plan.reasoning),
        query_preview(state["query"]),
    )

    reasonings = state.get("reasonings", [])
    reasonings.append(plan.reasoning)
    
    if plan.done:
        return {
            "done": True,
            "reasoning": plan.reasoning,
            "reasonings": reasonings,
        }
    
    return {
        "subquestion": plan.subquestion,
        "reasoning": plan.reasoning,
        "reasonings": reasonings,
        "hop": hop + 1,
    }


# --- Retrieve evidence using your existing retriever ---
def retrieve_node(state: State) -> State:
    """Retrieve documents for current subquestion."""
    docs = rag_service.retrieve(state["subquestion"])

    return {"last_docs": docs}


# --- Update notes (store what you learned this hop) ---
def notes_node(state: State) -> State:
    """
    Extract factual evidence from retrieved documents 
    for current subquestion in multi-hop RAG.
    """
    notes = state.get("notes", [])
    subquestions = state.get("subquestions", [])
    docs = state.get("last_docs", [])
    notes_src_docs = state.get("notes_src_docs", [])

    top_docs = docs[:3]
    notes_src_docs.extend(top_docs)

    hop_sources = format_sources(top_docs)
    subquestion = state["subquestion"]
    summary = llm.invoke(str(notes_prompt_template).format(
        subquestion=subquestion,
        sources=hop_sources,
    )).content.strip()

    summary = summary.strip()
    if summary != "NONE" and summary:
        notes.append(summary)
    subquestions.append(subquestion)
    
    return {"notes": notes, "notes_src_docs": notes_src_docs, "subquestions": subquestions}


def continue_or_end_multihop_rag(state: State) -> str:
    """Decide whether to continue multi-hop RAG or finish."""
    if state.get("done"):
        return "final_multihop_rag"
    return "retrieve"


# --- Final answer ---
def final_multihop_rag_node(state: State) -> State:
    """Compile all notes obtained with multi-hop RAG into final answer."""
    notes = state.get("notes", [])
    notes_src_docs = dedupe_docs(state.get("notes_src_docs", []))

    sources_txt = format_sources(notes_src_docs)

    joined_notes = "\n\n".join(notes)

    answer = rag_service.llm.invoke(str(final_multihop_prompt_template).format(
        query=state["query"],
        chat_history=format_chat_history(state.get("chat_history")),
        notes=joined_notes,
    )).content

    return {
        **state,
        "answer": answer,
        "sources": sources_txt,
    }

# --- Assemble graph ---
g = StateGraph(State)

g.add_node("route", route_node)
g.add_node("general", general_node)
g.add_node("clarify", clarify_node)
g.add_node("single_hop_rag", single_hop_rag_node)
g.add_node("plan_multihop_rag", plan_multihop_rag_node)
g.add_node("retrieve", retrieve_node)
g.add_node("notes_rag", notes_node)
g.add_node("final_multihop_rag", final_multihop_rag_node)

g.set_entry_point("route")
g.add_conditional_edges(
    "route",
    route_next,
    ["single_hop_rag", "plan_multihop_rag", "general", "clarify"],
)


g.add_conditional_edges(
    "plan_multihop_rag",
    continue_or_end_multihop_rag,
    ['retrieve', 'final_multihop_rag'],
)
g.add_edge("retrieve", "notes_rag")
g.add_edge("notes_rag", "plan_multihop_rag")

g.add_edge("single_hop_rag", END)
g.add_edge("final_multihop_rag", END)
g.add_edge("general", END)
g.add_edge("clarify", END)

app = g.compile()
