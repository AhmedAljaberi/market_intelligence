"""
Search Agent — gathers real-time market intelligence from the web.

Tools:
  - Primary:  Tavily Search API  (if TAVILY_API_KEY is set)
  - Fallback: DuckDuckGo Search  (always available, no API key)
"""

from __future__ import annotations
import os
import json
import logging
from typing import List

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_anthropic import ChatAnthropic

from graph.state import AgentState, SearchOutput

logger = logging.getLogger(__name__)


# ─── Tool helpers ─────────────────────────────────────────────────────────────

def _tavily_search(query: str, max_results: int = 5) -> List[str]:
    """Search using Tavily API (rich, AI-optimized results)."""
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        response = client.search(query=query, max_results=max_results, search_depth="advanced")
        snippets = []
        for r in response.get("results", []):
            title   = r.get("title", "")
            content = r.get("content", "")
            url     = r.get("url", "")
            snippets.append(f"[{title}] {content}  (Source: {url})")
        return snippets
    except Exception as e:
        logger.warning(f"Tavily search failed: {e}. Falling back to DuckDuckGo.")
        return []


def _duckduckgo_search(query: str, max_results: int = 6) -> List[str]:
    """Search using DuckDuckGo (free, no API key required)."""
    try:
        from duckduckgo_search import DDGS
        snippets = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                title = r.get("title", "")
                body  = r.get("body", "")
                href  = r.get("href", "")
                snippets.append(f"[{title}] {body}  (Source: {href})")
        return snippets
    except Exception as e:
        logger.error(f"DuckDuckGo search failed: {e}")
        return [f"Search failed for query: {query}. Error: {str(e)}"]


def web_search(query: str, max_results: int = 5) -> List[str]:
    """Smart search: try Tavily first, fall back to DuckDuckGo."""
    if os.environ.get("TAVILY_API_KEY"):
        results = _tavily_search(query, max_results)
        if results:
            return results
    return _duckduckgo_search(query, max_results)


# ─── Build smart search queries ──────────────────────────────────────────────

def _generate_search_queries(topic: str, feedback: str = "", llm: ChatAnthropic = None) -> List[str]:
    """Use the LLM to generate targeted search queries for the topic."""
    feedback_context = ""
    if feedback:
        feedback_context = f"\n\nPrevious analysis had these gaps that need filling:\n{feedback}"

    prompt = f"""You are a strategic research analyst. Generate exactly 4 targeted search queries for:

Topic: {topic}{feedback_context}

Rules:
- Each query must be specific and Google-optimized (no filler words)
- Cover: current market size, key players, recent trends, and risks/challenges
- If feedback is provided, prioritize queries that fill the identified gaps
- Return ONLY a JSON array of 4 strings, nothing else.

Example format: ["query one", "query two", "query three", "query four"]"""

    response = llm.invoke([HumanMessage(content=prompt)])
    try:
        queries = json.loads(response.content.strip())
        return queries[:4] if isinstance(queries, list) else [topic]
    except Exception:
        # Fallback to manual queries
        return [
            f"{topic} market size and growth 2024 2025",
            f"{topic} key players competitive landscape",
            f"{topic} trends opportunities challenges",
            f"{topic} risks disruptions recent news",
        ]


# ─── Search Agent Node ────────────────────────────────────────────────────────

def search_agent_node(state: AgentState) -> AgentState:
    """
    LangGraph node: Researches the topic using web search tools.
    Re-runs with targeted queries if the Reviewer flagged gaps.
    """
    logger.info("🔍 Search Agent activated")

    llm = ChatAnthropic(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        temperature=0.2,
        api_key=os.environ.get("ANTHROPIC_API_KEY"),
    )

    topic    = state["topic"]
    feedback = state.get("review_feedback", "")
    existing = state.get("raw_search_results", [])

    # Generate smart search queries
    queries = _generate_search_queries(topic, feedback, llm)
    logger.info(f"   Queries: {queries}")

    # Execute searches
    all_results: List[str] = list(existing)  # Keep prior results if re-running
    for query in queries:
        results = web_search(query, max_results=4)
        all_results.extend(results)
        logger.info(f"   ✓ '{query}' → {len(results)} results")

    # Deduplicate by content similarity (simple hash-based)
    seen, unique = set(), []
    for r in all_results:
        key = r[:120]
        if key not in seen:
            seen.add(key)
            unique.append(r)

    logger.info(f"   Total unique snippets: {len(unique)}")

    return {
        **state,
        "raw_search_results":  unique,
        "search_queries_used": list(state.get("search_queries_used", [])) + queries,
        "next_agent":          "analyst_agent",
        "status":              "in_progress",
    }
