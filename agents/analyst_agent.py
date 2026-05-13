"""
Analyst Agent — transforms raw search data into structured strategic intelligence.

Produces:
  - Executive Summary
  - SWOT Analysis
  - Key Market Trends
  - Risk Assessment
  - Actionable Opportunities
"""

from __future__ import annotations
import os
import json
import logging

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_anthropic import ChatAnthropic

from graph.state import AgentState, AnalystOutput, SWOTAnalysis

logger = logging.getLogger(__name__)


ANALYST_SYSTEM_PROMPT = """You are a Senior Market Intelligence Analyst at a top-tier strategy consulting firm (McKinsey-level).

Your responsibilities:
1. Synthesize raw, unstructured web research into actionable strategic intelligence
2. Identify patterns, trends, and signals across all data points
3. Produce rigorous SWOT analyses with specific, evidence-backed points
4. Flag risks honestly — never over-hype opportunities
5. Be concise but thorough; every claim must be traceable to the research data

Output format: You MUST return a valid JSON object matching the AnalystOutput schema exactly.
Do NOT include markdown code fences or any text outside the JSON."""


def analyst_agent_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Analyzes raw search results and produces structured intelligence.
    """
    logger.info("📊 Analyst Agent activated")

    llm = ChatAnthropic(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        temperature=0.3,
        api_key=os.environ.get("ANTHROPIC_API_KEY"),
    )

    topic          = state["topic"]
    search_results = state.get("raw_search_results", [])
    feedback       = state.get("review_feedback", "")
    iteration      = state.get("iteration_count", 0)

    # Format search data
    formatted_data = "\n\n".join([f"[{i+1}] {r}" for i, r in enumerate(search_results)])

    # Build feedback context
    feedback_context = ""
    if feedback and iteration > 0:
        feedback_context = f"""
⚠️  REVIEWER FEEDBACK FROM PREVIOUS ITERATION (must address these gaps):
{feedback}

Ensure your updated analysis directly addresses every point raised above.
"""

    user_prompt = f"""Analyze the following market intelligence data for: **{topic}**
{feedback_context}
=== RAW RESEARCH DATA ===
{formatted_data}
=== END OF DATA ===

Produce a comprehensive strategic analysis. Return ONLY valid JSON matching this exact schema:

{{
  "executive_summary": "string (2-3 sentences, high-level takeaway)",
  "swot": {{
    "strengths": ["string", ...],
    "weaknesses": ["string", ...],
    "opportunities": ["string", ...],
    "threats": ["string", ...]
  }},
  "key_trends": ["string", ...],
  "risks": ["string", ...],
  "opportunities": ["string", ...],
  "confidence_score": integer (1-10 based on data richness)
}}

Requirements:
- Each SWOT point must cite specific evidence from the data
- Minimum 3 items per SWOT category
- At least 4 key trends, 4 risks, 4 opportunities
- Be critical and honest; avoid consulting-speak platitudes"""

    response = llm.invoke([
        SystemMessage(content=ANALYST_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])

    # Parse structured output
    raw_text = response.content.strip()
    # Strip markdown fences if present
    if raw_text.startswith("```"):
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
    raw_text = raw_text.strip()

    try:
        data = json.loads(raw_text)
        analysis = AnalystOutput(
            executive_summary = data["executive_summary"],
            swot              = SWOTAnalysis(**data["swot"]),
            key_trends        = data["key_trends"],
            risks             = data["risks"],
            opportunities     = data["opportunities"],
            confidence_score  = data["confidence_score"],
        )
        # Format as structured markdown report
        report = _format_analysis_report(topic, analysis)
        logger.info(f"   ✓ Analysis complete (confidence: {analysis.confidence_score}/10)")

    except Exception as e:
        logger.error(f"   ✗ Failed to parse analyst output: {e}")
        report = raw_text  # Use raw output as fallback

    return {
        **state,
        "analysis_report": report,
        "iteration_count": iteration + 1,
        "next_agent":      "reviewer_agent",
        "status":          "in_progress",
    }


def _format_analysis_report(topic: str, analysis: AnalystOutput) -> str:
    """Format the structured analysis into a clean markdown report."""

    def bullet_list(items: list) -> str:
        return "\n".join(f"  • {item}" for item in items)

    return f"""# Market Intelligence Report: {topic}

## Executive Summary
{analysis.executive_summary}

---

## SWOT Analysis

### 💪 Strengths
{bullet_list(analysis.swot.strengths)}

### ⚠️ Weaknesses
{bullet_list(analysis.swot.weaknesses)}

### 🚀 Opportunities
{bullet_list(analysis.swot.opportunities)}

### 🔴 Threats
{bullet_list(analysis.swot.threats)}

---

## Key Market Trends
{bullet_list(analysis.key_trends)}

---

## Risk Assessment
{bullet_list(analysis.risks)}

---

## Strategic Opportunities
{bullet_list(analysis.opportunities)}

---

*Analyst Confidence Score: {analysis.confidence_score}/10*"""
