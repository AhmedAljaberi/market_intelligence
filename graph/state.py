"""
State definitions for the Market Intelligence Multi-Agent System.
Uses TypedDict for LangGraph compatibility + Pydantic for structured output validation.
"""

from __future__ import annotations
from typing import TypedDict, Optional, List
from pydantic import BaseModel, Field
from enum import Enum


# ─── Routing Enum ────────────────────────────────────────────────────────────

class AgentName(str, Enum):
    MANAGER  = "manager"
    SEARCH   = "search_agent"
    ANALYST  = "analyst_agent"
    REVIEWER = "reviewer_agent"
    END      = "__end__"


# ─── LangGraph State (TypedDict) ──────────────────────────────────────────────

class AgentState(TypedDict):
    """
    The shared state that flows through every node in the LangGraph.
    Each agent reads from and writes to this state.
    """
    # Core input
    topic: str                          # Research topic / company / industry

    # Search Agent output
    raw_search_results: List[str]       # Raw snippets from web search
    search_queries_used: List[str]      # Queries that were run

    # Analyst Agent output
    analysis_report: str                # Full structured analysis (SWOT, trends, risks)

    # Reviewer Agent output
    review_feedback: str                # Critique and improvement notes
    review_score: int                   # Quality score 1-10
    review_passed: bool                 # Whether analysis passed the quality bar

    # Manager / Flow control
    next_agent: str                     # Which agent to call next
    iteration_count: int                # How many analyst→reviewer loops ran
    max_iterations: int                 # Safety cap on loops

    # Final output
    final_report: str                   # Polished, executive-ready report
    status: str                         # "in_progress" | "complete" | "error"
    error_message: Optional[str]        # Error details if status == "error"


# ─── Pydantic Structured Outputs ─────────────────────────────────────────────

class SearchOutput(BaseModel):
    """Structured output from the Search Agent."""
    queries_used: List[str] = Field(description="Search queries that were executed")
    results: List[str] = Field(description="List of relevant information snippets gathered")
    source_summary: str = Field(description="Brief summary of information quality and coverage")


class SWOTAnalysis(BaseModel):
    """Classic SWOT breakdown."""
    strengths: List[str] = Field(description="Internal strengths and competitive advantages")
    weaknesses: List[str] = Field(description="Internal weaknesses and limitations")
    opportunities: List[str] = Field(description="External opportunities in the market")
    threats: List[str] = Field(description="External threats and competitive risks")


class AnalystOutput(BaseModel):
    """Structured output from the Analyst Agent."""
    executive_summary: str = Field(description="2-3 sentence executive summary")
    swot: SWOTAnalysis = Field(description="SWOT analysis")
    key_trends: List[str] = Field(description="Top market or industry trends identified")
    risks: List[str] = Field(description="Key risks ranked by severity")
    opportunities: List[str] = Field(description="Actionable opportunities")
    confidence_score: int = Field(ge=1, le=10, description="Analyst confidence in data quality (1-10)")


class ReviewerOutput(BaseModel):
    """Structured output from the Reviewer Agent."""
    score: int = Field(ge=1, le=10, description="Overall quality score (1-10)")
    passed: bool = Field(description="True if analysis meets quality threshold (score >= 7)")
    strengths_of_analysis: List[str] = Field(description="What the analysis did well")
    gaps_and_improvements: List[str] = Field(description="What is missing or shallow")
    specific_follow_up_questions: List[str] = Field(description="Specific questions the search agent should answer next")
    verdict: str = Field(description="One-sentence verdict on the analysis quality")
