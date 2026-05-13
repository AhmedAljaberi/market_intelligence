# 🤖 Market Intelligence Multi-Agent System

> **An Agentic AI pipeline** that autonomously researches, analyzes, reviews, and delivers executive-grade market intelligence reports — powered by LangGraph, Claude, and real-time web search.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-orange?logo=langchain)](https://github.com/langchain-ai/langgraph)
[![Claude](https://img.shields.io/badge/LLM-Claude%20Sonnet-purple?logo=anthropic)](https://anthropic.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 🎯 What This Project Does

Given a topic like `"Generative AI market 2025"` or `"Fintech landscape Middle East"`, this system:

1. **Searches** the web autonomously using multiple targeted queries
2. **Analyzes** the raw data into a structured SWOT report with trends and risks
3. **Reviews** its own work and loops back if the quality isn't good enough
4. **Writes** a polished, executive-ready intelligence brief

No human intervention between steps. This is genuine agentic behavior.

---

## 🏗️ Architecture

```
                    ┌─────────────────────────────────────────┐
                    │           (score < 7: re-research)      │
  START ──► search_agent ──► analyst_agent ──► reviewer_agent ┤
                    ▲                               │         │
                    └───────────────────────────────┘         │
                                                              │  (score ≥ 7)
                                                              ▼
                                                      manager_node ──► END
                                                      (Writer Agent)
```

### Agents

| Agent | Role | Tools |
|-------|------|-------|
| **Search Agent** | Gathers real-time data from the web | DuckDuckGo / Tavily |
| **Analyst Agent** | Transforms raw data → SWOT + trends + risks | Claude (structured JSON) |
| **Reviewer Agent** | Scores quality (1-10) and demands improvements | Claude (critic mode) |
| **Manager / Writer** | Orchestrates flow + writes the final report | Claude (writer mode) |

---

## 🧠 Why This Is Genuinely "Agentic"

Most "AI pipelines" are just chained LLM calls. This system is different:

### 1. 🔄 Iterative (Self-Improving Loop)
The Reviewer agent scores the analysis on a 1–10 scale. If the score is below 7, it generates **specific follow-up research questions** and routes back to the Search agent. The system improves itself through multiple cycles — without human input.

### 2. 🛠️ Tool-Using
The Search agent uses real web search tools (Tavily API or DuckDuckGo) to gather **live information** that didn't exist at training time. It dynamically generates targeted search queries based on the topic and any gaps identified by the Reviewer.

### 3. 🎯 Goal-Directed & Autonomous
Once you provide a topic, the system:
- Decides what to search for
- Decides when the research is complete
- Decides when the analysis meets quality standards
- Decides when to write the final report

No hardcoded steps. The agents decide the path.

### 4. 📊 Structured State Management (LangGraph)
All agents share a `TypedDict` state object. Each agent reads the current state and writes its output back — enabling true multi-agent coordination without brittle prompt chaining.

### 5. 🏗️ Pydantic-Validated Outputs
Every agent produces output validated against a Pydantic schema (`SearchOutput`, `AnalystOutput`, `ReviewerOutput`). This eliminates hallucinated structures and makes the pipeline reliable in production.

---

## 📁 Project Structure

```
market_intelligence/
├── main.py                    # Entry point — CLI interface
├── config.py                  # Environment validation & logging setup
├── requirements.txt           # Python dependencies
├── .env.example               # Environment template
│
├── graph/
│   ├── state.py               # AgentState (TypedDict) + Pydantic schemas
│   └── workflow.py            # LangGraph StateGraph definition
│
├── agents/
│   ├── search_agent.py        # Web search + query generation
│   ├── analyst_agent.py       # SWOT + trend analysis
│   ├── reviewer_agent.py      # Quality gate + feedback generation
│   └── manager_agent.py       # Flow orchestration + final report writing
│
└── utils/
    └── display.py             # Rich terminal output formatting
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/market-intelligence-agents.git
cd market-intelligence-agents

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
```

Edit `.env`:
```env
ANTHROPIC_API_KEY=sk-ant-your-key-here   # Required — get at console.anthropic.com
TAVILY_API_KEY=tvly-your-key-here        # Optional — better search (tavily.com free tier)
```

### 3. Run

```bash
# Interactive mode (prompts for topic)
python main.py

# Direct topic via CLI
python main.py --topic "Electric Vehicle market Saudi Arabia"

# Save output to specific file
python main.py --topic "SaaS B2B trends 2025" --output reports/saas.md

# Disable streaming (print only the final result)
python main.py --topic "Fintech Middle East" --no-stream
```

---

## 📄 Sample Output

```
╔══════════════════════════════════════════════════════════════════╗
║         MARKET INTELLIGENCE REPORT — CONFIDENTIAL               ║
╠══════════════════════════════════════════════════════════════════╣
║  Topic:      Generative AI market 2025                          ║
║  Generated:  May 13, 2025 at 14:32                              ║
║  Sources:    47 data snippets from 8 targeted queries           ║
║  Iterations: 2 analyst-reviewer cycle(s)                        ║
║  QA Score:   8/10                                               ║
╚══════════════════════════════════════════════════════════════════╝

## INTELLIGENCE BRIEF
The generative AI market reached $45B in 2024 and is projected...

## MARKET LANDSCAPE
...

## STRATEGIC RECOMMENDATIONS
1. Focus on vertical-specific models over general-purpose...
```

---

## ⚙️ Configuration

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | ✅ | — | Your Anthropic API key |
| `ANTHROPIC_MODEL` | ❌ | `claude-sonnet-4-20250514` | Claude model to use |
| `TAVILY_API_KEY` | ❌ | — | Tavily API key (falls back to DuckDuckGo) |
| `LOG_LEVEL` | ❌ | `INFO` | `DEBUG` / `INFO` / `WARNING` |
| `OUTPUT_DIR` | ❌ | `reports` | Where to save generated reports |

---

## 🔬 Technical Deep Dive

### LangGraph State Machine
The workflow uses `StateGraph(AgentState)` with:
- **Linear edges**: `search → analyst → reviewer`
- **Conditional edge**: `reviewer → search` (loop) OR `reviewer → manager` (finish)
- **Hard safety cap**: 3 maximum iterations to prevent infinite loops

### Search Strategy
The Search agent uses the LLM to generate 4 targeted queries per run. On re-runs (triggered by Reviewer feedback), queries are specifically crafted to fill the identified gaps rather than repeat the same searches.

### Quality Gate
The Reviewer uses a strict 10-point rubric covering:
- Evidence quality and specificity
- Completeness (all key dimensions covered)
- Depth of insights (actionable vs. superficial)
- Balance between opportunities and risks

---

## 🛠️ Extending the System

### Add a New Agent
```python
# 1. Create agents/my_agent.py
def my_agent_node(state: AgentState) -> AgentState:
    ...
    return {**state, "my_output": result, "next_agent": "manager"}

# 2. Register in graph/workflow.py
workflow.add_node("my_agent", my_agent_node)
workflow.add_edge("analyst_agent", "my_agent")
workflow.add_edge("my_agent", "reviewer_agent")
```

### Swap the LLM
Replace `ChatAnthropic` with any LangChain-compatible LLM:
```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o")
```

---

## 📜 License

MIT — use freely, commercially or otherwise.

---

## 🙏 Built With

- [LangGraph](https://github.com/langchain-ai/langgraph) — Agent orchestration & state management
- [Anthropic Claude](https://anthropic.com) — Core reasoning engine
- [DuckDuckGo Search](https://github.com/deedy5/duckduckgo_search) — Free web search
- [Tavily](https://tavily.com) — AI-optimized web search (optional)
- [Pydantic](https://pydantic.dev) — Structured output validation
- [Rich](https://github.com/Textualize/rich) — Beautiful terminal output
