"""
Manager Agent — orchestrates the entire pipeline.

Dual role:
  1. Routing: Reads `next_agent` from state and decides graph transitions
  2. Writer:  Produces the final polished, executive-ready report

The Manager is the only agent with visibility into the full pipeline history.
"""

from __future__ import annotations
import os
import logging
from datetime import datetime

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_anthropic import ChatAnthropic

from graph.state import AgentState

logger = logging.getLogger(__name__)


WRITER_SYSTEM_PROMPT = """You are a Senior Partner at a top-tier strategic intelligence firm.
You write executive-level market intelligence reports that are:
  - Clear, structured, and actionable
  - Written in professional business English
  - Free of jargon and consulting clichés
  - Backed by specific data points from the research
  - Structured for a busy C-suite audience (key insights first)

The report should be compelling, credible, and immediately actionable."""


def manager_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Writes the final polished executive report.
    Called after the Reviewer approves the analysis.
    """
    logger.info("✍️  Manager/Writer Agent activated — generating final report")

    llm = ChatAnthropic(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        temperature=0.4,
        api_key=os.environ.get("ANTHROPIC_API_KEY"),
    )

    topic          = state["topic"]
    analysis       = state.get("analysis_report", "")
    review_score   = state.get("review_score", "N/A")
    iterations     = state.get("iteration_count", 1)
    queries        = state.get("search_queries_used", [])
    snippets_count = len(state.get("raw_search_results", []))
    timestamp      = datetime.now().strftime("%B %d, %Y at %H:%M")

    user_prompt = f"""Transform this market intelligence analysis into a polished, final executive report.

Topic: {topic}
Research: {snippets_count} data sources, {len(queries)} search queries, {iterations} analysis iteration(s)
Quality Score: {review_score}/10

=== APPROVED ANALYSIS ===
{analysis}
=== END ANALYSIS ===

Write a comprehensive, professional report with these exact sections:

1. **INTELLIGENCE BRIEF** — One-paragraph snapshot (what, why it matters, key number)
2. **MARKET LANDSCAPE** — Current state of the market (size, growth, key dynamics)
3. **COMPETITIVE INTELLIGENCE** — Key players, market share patterns, positioning
4. **STRATEGIC OPPORTUNITIES** — Top 3-5 opportunities with rationale
5. **RISK REGISTER** — Top 3-5 risks with likelihood and impact assessment
6. **STRATEGIC RECOMMENDATIONS** — 3-5 specific, actionable recommendations for a new entrant or investor
7. **KEY INDICATORS TO WATCH** — 3-5 metrics/signals that indicate market shifts

Formatting rules:
- Use clear markdown headers
- Use bullet points for lists, not paragraphs
- Bold the most important numbers and insights
- Keep each section focused and concise
- End with a "CONFIDENCE & METHODOLOGY" note"""

    response = llm.invoke([
        SystemMessage(content=WRITER_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])

    # Build the complete final report
    header = f"""╔══════════════════════════════════════════════════════════════════╗
║         MARKET INTELLIGENCE REPORT — CONFIDENTIAL               ║
╠══════════════════════════════════════════════════════════════════╣
║  Topic:      {topic:<51}║
║  Generated:  {timestamp:<51}║
║  Sources:    {snippets_count} data snippets from {len(queries)} targeted queries{' '*(24-len(str(snippets_count))-len(str(len(queries))))}║
║  Iterations: {iterations} analyst-reviewer cycle(s){' '*(37-len(str(iterations)))}║
║  QA Score:   {review_score}/10{' '*(48-len(str(review_score)))}║
╚══════════════════════════════════════════════════════════════════╝

"""

    final_report = header + response.content

    logger.info("   ✓ Final report generated successfully")

    return {
        **state,
        "final_report": final_report,
        "next_agent":   "__end__",
        "status":       "complete",
    }


def route_from_reviewer(state: AgentState) -> str:
    """
    Conditional edge function: routes from reviewer back to search or to manager.
    LangGraph calls this to determine the next node after 'reviewer_agent'.
    """
    next_agent = state.get("next_agent", "manager")
    logger.info(f"   Router → {next_agent}")
    return next_agent
