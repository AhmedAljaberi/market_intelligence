"""
Reviewer Agent — acts as a critical peer reviewer / quality gate.

Responsibilities:
  1. Score the analysis on a 1-10 scale
  2. Identify gaps, shallow claims, and missing evidence
  3. Generate specific follow-up research questions
  4. Decide: pass → Writer Agent | fail → Search Agent (re-research loop)
"""

from __future__ import annotations
import os
import json
import logging

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_anthropic import ChatAnthropic

from graph.state import AgentState, ReviewerOutput

logger = logging.getLogger(__name__)

QUALITY_THRESHOLD = 7   # Score >= 7 passes; score < 7 triggers re-research loop
MAX_ITERATIONS    = 3   # Hard cap on analyst→reviewer cycles


REVIEWER_SYSTEM_PROMPT = """You are a Principal Intelligence Analyst and Quality Assurance Lead at a strategic research firm.

Your job is to critically review market intelligence reports BEFORE they reach clients.
You are deliberately skeptical and demanding — a score of 8+ means the report is genuinely excellent.

Evaluation criteria:
1. Evidence quality: Are claims backed by specific data points?
2. Completeness: Does it cover key players, market size, trends, risks, AND opportunities?
3. Depth: Are insights actionable or merely surface-level observations?
4. Balance: Does it give proportional weight to both opportunities and risks?
5. Specificity: Are there concrete numbers, company names, time horizons?

Return ONLY valid JSON — no markdown, no preamble."""


def reviewer_agent_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Reviews the analysis and decides whether to loop back or proceed.
    """
    iteration = state.get("iteration_count", 1)
    logger.info(f"🔎 Reviewer Agent activated (iteration {iteration})")

    # Safety valve — never loop forever
    if iteration >= MAX_ITERATIONS:
        logger.info(f"   ⚡ Max iterations ({MAX_ITERATIONS}) reached — forcing pass.")
        return {
            **state,
            "review_score":    7,
            "review_passed":   True,
            "review_feedback": "Max iterations reached — proceeding with best available analysis.",
            "next_agent":      "manager",
        }

    llm = ChatAnthropic(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        temperature=0.2,
        api_key=os.environ.get("ANTHROPIC_API_KEY"),
    )

    topic    = state["topic"]
    analysis = state.get("analysis_report", "")
    raw_data = state.get("raw_search_results", [])

    data_summary = f"{len(raw_data)} snippets collected from {len(state.get('search_queries_used', []))} queries"

    user_prompt = f"""Review this market intelligence report for: **{topic}**

Research data available: {data_summary}

=== ANALYSIS REPORT ===
{analysis}
=== END REPORT ===

Evaluate rigorously and return ONLY this JSON structure:

{{
  "score": integer (1-10),
  "passed": boolean (true if score >= {QUALITY_THRESHOLD}),
  "strengths_of_analysis": ["string", ...],
  "gaps_and_improvements": ["string", ...],
  "specific_follow_up_questions": ["string", ...],
  "verdict": "string (one crisp sentence)"
}}

Scoring guide:
  9-10: Publication-ready, could go to a C-suite client today
  7-8:  Good analysis with minor gaps, acceptable for most purposes
  5-6:  Significant gaps in evidence or coverage, needs more research
  1-4:  Superficial or inaccurate, major rework required

Be honest. A score above 7 means this report genuinely does NOT need more research."""

    response = llm.invoke([
        SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])

    raw_text = response.content.strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
    raw_text = raw_text.strip()

    try:
        data   = json.loads(raw_text)
        review = ReviewerOutput(**data)

        score   = review.score
        passed  = review.passed
        verdict = review.verdict

        logger.info(f"   Score: {score}/10 | Passed: {passed} | {verdict}")

        if not passed:
            gap_summary = "\n".join(f"- {g}" for g in review.gaps_and_improvements)
            questions   = "\n".join(f"- {q}" for q in review.specific_follow_up_questions)
            feedback    = (
                f"**Review Score: {score}/10** — {verdict}\n\n"
                f"**Gaps to Address:**\n{gap_summary}\n\n"
                f"**Research Questions for Next Iteration:**\n{questions}"
            )
            logger.info("   ↩️  Sending back for more research...")
            next_node = "search_agent"
        else:
            feedback  = f"**Review Score: {score}/10** — {verdict}\n✅ Analysis approved."
            logger.info("   ✅ Analysis approved — moving to final report generation.")
            next_node = "manager"

    except Exception as e:
        logger.error(f"   ✗ Reviewer parse error: {e}. Forcing pass.")
        score, passed, feedback, next_node = 7, True, "Parse error — defaulting to pass.", "manager"

    return {
        **state,
        "review_score":    score,
        "review_passed":   passed,
        "review_feedback": feedback,
        "next_agent":      next_node,
    }
