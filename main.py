#!/usr/bin/env python3
"""
Market Intelligence Multi-Agent System
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Entry point: validates config, builds the LangGraph, runs the pipeline,
streams real-time agent updates, and saves the final report.

Usage:
    python main.py
    python main.py --topic "Electric Vehicle Market in Saudi Arabia"
    python main.py --topic "OpenAI competitive landscape" --output reports/openai.md
"""

from __future__ import annotations
import os
import sys
import argparse
import logging
from datetime import datetime
from pathlib import Path

# ── Config & setup ────────────────────────────────────────────────────────────
from config import validate_config, setup_logging

config = validate_config()
setup_logging(config["log_level"])
logger = logging.getLogger(__name__)

# ── Project imports ───────────────────────────────────────────────────────────
from graph.state    import AgentState
from graph.workflow import compile_workflow
from utils.display  import (
    print_banner, print_step, print_section,
    print_success, print_error, print_info,
    print_final_report, stream_agent_update,
)


# ─── Default topics for demo ─────────────────────────────────────────────────
EXAMPLE_TOPICS = [
    "Generative AI market 2025",
    "Electric Vehicle market Saudi Arabia",
    "Fintech landscape Middle East",
    "Cloud computing market AWS vs Azure vs Google",
    "SaaS B2B market trends",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Market Intelligence Multi-Agent System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Examples:
  python main.py
  python main.py --topic "Generative AI market 2025"
  python main.py --topic "Saudi fintech" --output reports/fintech.md
  python main.py --topic "EV market" --no-stream

Example topics:
{chr(10).join(f'  • {t}' for t in EXAMPLE_TOPICS)}
        """,
    )
    parser.add_argument(
        "--topic", "-t",
        type=str,
        default=None,
        help="Research topic (company, industry, or market to analyze)",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output file path for the final report (default: reports/<topic>.md)",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        default=False,
        help="Disable streaming; print final result only",
    )
    return parser.parse_args()


def get_topic(args: argparse.Namespace) -> str:
    """Get the research topic interactively or from CLI args."""
    if args.topic:
        return args.topic.strip()

    print_banner()
    print("\n📌 Example topics:")
    for i, t in enumerate(EXAMPLE_TOPICS, 1):
        print(f"   {i}. {t}")

    topic = input("\n🎯 Enter your research topic (or press Enter for example #1): ").strip()
    if not topic:
        topic = EXAMPLE_TOPICS[0]
        print_info(f"Using default topic: {topic}")
    return topic


def build_initial_state(topic: str) -> AgentState:
    """Build the initial LangGraph state."""
    return AgentState(
        topic                = topic,
        raw_search_results   = [],
        search_queries_used  = [],
        analysis_report      = "",
        review_feedback      = "",
        review_score         = 0,
        review_passed        = False,
        next_agent           = "search_agent",
        iteration_count      = 0,
        max_iterations       = 3,
        final_report         = "",
        status               = "in_progress",
        error_message        = None,
    )


def get_output_path(topic: str, custom_path: str | None) -> Path:
    """Determine where to save the output report."""
    if custom_path:
        return Path(custom_path)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(c if c.isalnum() or c in " _-" else "_" for c in topic)
    safe_name = safe_name.replace(" ", "_")[:50].lower()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return output_dir / f"{safe_name}_{timestamp}.md"


def run_pipeline(topic: str, stream: bool = True) -> str:
    """
    Main pipeline runner.
    Returns the final report as a string.
    """
    print_section(f"Researching: {topic}")
    print_info(f"Model: {config['anthropic_model']}")
    search_engine = "Tavily" if config.get("tavily_api_key") else "DuckDuckGo (free)"
    print_info(f"Search engine: {search_engine}")
    print_info("Starting multi-agent pipeline...\n")

    # Build workflow
    app = compile_workflow()

    # Initial state
    initial_state = build_initial_state(topic)

    start_time = datetime.now()

    if stream:
        # ── Streaming mode: see each agent as it completes ────────────
        final_state = None
        for event in app.stream(initial_state):
            stream_agent_update(event)
            # LangGraph stream events are dicts of {node_name: state_update}
            # The last event contains the final state
            for node_name, state_update in event.items():
                if isinstance(state_update, dict):
                    final_state = state_update
    else:
        # ── Non-streaming mode: wait for full completion ──────────────
        print_info("Running pipeline... (this may take 30-60 seconds)")
        final_state = app.invoke(initial_state)

    elapsed = (datetime.now() - start_time).seconds

    if not final_state or not final_state.get("final_report"):
        print_error("Pipeline completed but no final report was generated.")
        return "Error: No report generated."

    print_success(f"Pipeline completed in {elapsed}s | "
                  f"Iterations: {final_state.get('iteration_count', 1)} | "
                  f"QA Score: {final_state.get('review_score', 'N/A')}/10")

    return final_state["final_report"]


def main() -> None:
    args = parse_args()

    try:
        # Get topic
        topic = get_topic(args)
        if not args.topic:  # Only print banner here if not already printed
            pass
        else:
            print_banner()

        # Run the pipeline
        final_report = run_pipeline(topic, stream=not args.no_stream)

        # Save and display
        output_path = get_output_path(topic, args.output)
        print_final_report(final_report, save_path=str(output_path))

    except KeyboardInterrupt:
        print_error("\nPipeline interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print_error(f"Fatal error: {e}")
        logger.exception("Unhandled exception in main pipeline")
        sys.exit(1)


if __name__ == "__main__":
    main()
