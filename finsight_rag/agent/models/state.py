import operator
from typing import Annotated, List, TypedDict

from langgraph.graph.message import add_messages
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage

from finsight_rag.agent.models.workflow import RouteModeType


class State(TypedDict, total=False):
    query: str
    messages: Annotated[List[BaseMessage], add_messages]
    chat_history: List[BaseMessage]
    done: bool
    route_mode: RouteModeType
    route_reasoning: str
    answer: str
    # Generated Artifacts
    artifacts: List[dict]
    # multi-hop
    hop: int
    max_hops: int
    subquestion: str
    reasoning: str
    reasonings: Annotated[List[str], operator.add]
    notes: Annotated[List[str], operator.add]
    subquestions: Annotated[List[str], operator.add]
    sources: str
    last_docs: List[Document]
    notes_src_docs: Annotated[List[Document], operator.add]