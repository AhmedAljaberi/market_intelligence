"""
Terminal output utilities — makes the pipeline visually clear in the terminal.
Uses Rich for beautiful console output (falls back to plain print if not available).
"""

from __future__ import annotations
import time
from typing import Optional

try:
    from rich.console import Console
    from rich.panel   import Panel
    from rich.text    import Text
    from rich.rule    import Rule
    from rich         import print as rprint
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False
    console = None


def print_banner() -> None:
    """Print the application banner."""
    banner = """
╔═══════════════════════════════════════════════════════╗
║    🤖  Market Intelligence Multi-Agent System         ║
║    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━       ║
║    Built with LangGraph + Claude + Web Search         ║
╚═══════════════════════════════════════════════════════╝
"""
    if RICH_AVAILABLE:
        console.print(Panel(
            "[bold cyan]🤖 Market Intelligence Multi-Agent System[/bold cyan]\n"
            "[dim]Built with LangGraph + Claude + Web Search[/dim]",
            border_style="cyan",
            padding=(1, 4),
        ))
    else:
        print(banner)


def print_step(step: str, message: str, emoji: str = "▶") -> None:
    """Print a pipeline step."""
    if RICH_AVAILABLE:
        console.print(f"\n[bold yellow]{emoji}  {step}[/bold yellow]  [dim]{message}[/dim]")
    else:
        print(f"\n{emoji}  [{step}] {message}")


def print_section(title: str) -> None:
    """Print a section divider."""
    if RICH_AVAILABLE:
        console.print(Rule(f"[bold]{title}[/bold]", style="blue"))
    else:
        print(f"\n{'─' * 60}")
        print(f"  {title}")
        print(f"{'─' * 60}")


def print_success(message: str) -> None:
    if RICH_AVAILABLE:
        console.print(f"[bold green]✅ {message}[/bold green]")
    else:
        print(f"✅ {message}")


def print_error(message: str) -> None:
    if RICH_AVAILABLE:
        console.print(f"[bold red]❌ {message}[/bold red]")
    else:
        print(f"❌ {message}")


def print_info(message: str) -> None:
    if RICH_AVAILABLE:
        console.print(f"[cyan]ℹ  {message}[/cyan]")
    else:
        print(f"ℹ  {message}")


def print_final_report(report: str, save_path: Optional[str] = None) -> None:
    """Print the final report to terminal and optionally save to file."""
    print_section("FINAL INTELLIGENCE REPORT")

    if RICH_AVAILABLE:
        from rich.markdown import Markdown
        console.print(Markdown(report))
    else:
        print(report)

    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(report)
        print_success(f"Report saved to: {save_path}")


def stream_agent_update(event: dict) -> None:
    """
    Print real-time updates as LangGraph streams each agent's state update.
    Called in the streaming loop in main.py.
    """
    agent_icons = {
        "search_agent":   ("🔍", "cyan",   "Search Agent"),
        "analyst_agent":  ("📊", "yellow", "Analyst Agent"),
        "reviewer_agent": ("🔎", "magenta","Reviewer Agent"),
        "manager":        ("✍️",  "green",  "Manager / Writer"),
    }

    for agent_key, state_update in event.items():
        icon, color, name = agent_icons.get(agent_key, ("▶", "white", agent_key))

        if RICH_AVAILABLE:
            console.print(f"\n[bold {color}]{icon}  {name} completed[/bold {color}]")
        else:
            print(f"\n{icon}  {name} completed")

        # Show key state info without dumping everything
        if isinstance(state_update, dict):
            if "search_queries_used" in state_update:
                queries = state_update["search_queries_used"]
                if RICH_AVAILABLE:
                    console.print(f"   [dim]Queries run so far: {len(queries)}[/dim]")
                else:
                    print(f"   Queries run so far: {len(queries)}")

            if "review_score" in state_update:
                score  = state_update.get("review_score", "?")
                passed = state_update.get("review_passed", False)
                status = "✅ PASSED" if passed else "↩️  NEEDS REWORK"
                if RICH_AVAILABLE:
                    color_status = "green" if passed else "red"
                    console.print(f"   [dim]Review score: {score}/10 — [{color_status}]{status}[/{color_status}][/dim]")
                else:
                    print(f"   Review score: {score}/10 — {status}")

            if "status" in state_update and state_update["status"] == "complete":
                print_success("Pipeline complete!")
