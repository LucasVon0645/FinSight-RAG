from typing import Literal, Any

from pydantic import BaseModel


RouteModeType = Literal["single_hop_rag", "multihop_rag", "general", "clarify", "mcp_tools"]



class RouteDecision(BaseModel):
    reasoning: str
    mode: RouteModeType


class HopPlan(BaseModel):
    reasoning: str
    subquestion: str
    done: bool = False