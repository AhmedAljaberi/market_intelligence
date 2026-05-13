"""
LangGraph Workflow — the state machine that connects all agents.

Flow:
                    ┌─────────────────────────────────────────┐
                    │                                         │
  START ──► search_agent ──► analyst_agent ──► reviewer_agent ┤
                    ▲                               │         │
                    │          (score < 7)          │         │
                    └───────────────────────────────┘         │
                                                              │  (score >= 7)
                                                              ▼
                                                      manager_node ──► END
"""

from __future__ import annotations
import logging

from langgraph.graph import StateGraph, END

from graph.state    import AgentState
from agents.search_agent   import search_agent_node
from agents.analyst_agent  import analyst_agent_node
from agents.reviewer_agent import reviewer_agent_node
from agents.manager_agent  import manager_node, route_from_reviewer

logger = logging.getLogger(__name__)


def build_workflow() -> StateGraph:
    """
    Constructs the LangGraph StateGraph with all agents and routing logic.

    Why this is genuinely 'Agentic':
      ✓ AUTONOMOUS: Agents decide what to research and how to analyze it
      ✓ TOOL-USING: Search agent uses real web search tools (Tavily/DuckDuckGo)
      ✓ ITERATIVE: Reviewer→Search loop continues until quality threshold is met
      ✓ GOAL-DIRECTED: Every agent works toward a single shared objective
      ✓ STATE-PERSISTENT: All agents share and modify a common state object
    """
    workflow = StateGraph(AgentState)

    # ── Register Nodes ────────────────────────────────────────────
    workflow.add_node("search_agent",   search_agent_node)
    workflow.add_node("analyst_agent",  analyst_agent_node)
    workflow.add_node("reviewer_agent", reviewer_agent_node)
    workflow.add_node("manager",        manager_node)

    # ── Entry Point ───────────────────────────────────────────────
    workflow.set_entry_point("search_agent")

    # ── Linear Edges ──────────────────────────────────────────────
    workflow.add_edge("search_agent",  "analyst_agent")
    workflow.add_edge("analyst_agent", "reviewer_agent")

    # ── Conditional Edge (the "Agentic Loop") ────────────────────
    # After reviewer runs, route_from_reviewer() returns either:
    #   "search_agent" → re-research cycle
    #   "manager"      → write final report → END
    workflow.add_conditional_edges(
        source="reviewer_agent",
        path=route_from_reviewer,
        path_map={
            "search_agent": "search_agent",
            "manager":      "manager",
        },
    )

    # ── Terminal Edge ─────────────────────────────────────────────
    workflow.add_edge("manager", END)

    return workflow


def compile_workflow():
    """Build and compile the workflow into a runnable graph."""
    workflow = build_workflow()
    app = workflow.compile()
    logger.info("✅ LangGraph workflow compiled successfully")
    return app
