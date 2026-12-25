# GenAI Lab: Agentic AI, Hands On

This repo is a hands-on lab for building **agentic AI systems**: LLM apps that plan, call tools, route work between agents, remember state, pause for a human, and stay inside safety rails.

It goes step by step, from a single agent to a full multi-node "agentic IDE" backend with checkpoints, time travel debugging and tracing. Everything runs against **local open models** (LM Studio / Ollama, for example `gpt-oss-20b`) through an OpenAI-compatible API, so you don't need a paid API key to try most of it.

---

## Agentic AI capabilities at a glance

| Capability | What it means | Where to see it |
|---|---|---|
| Tool calling | The agent decides when to call Python functions and uses the results | `1_overview`, `2_tools_mcp_rag`, `5_advanced_topics` |
| Multi-agent routing (handoffs) | A triage agent reads the question and hands it to the right specialist agent | `1_overview/code/demo_basic_openai_sdk_with_triage.py` |
| Multi-step tool planning | An agent chains tool calls (get today's date, work out the offset, compute a future date) | `today_agent` in the triage demo |
| ReAct agents | Reason, act, observe loop over tools (square root, RAG lookup) | `react_example_for_exercises.py` |
| MCP servers | Tools exposed over Model Context Protocol (stdio and streamable HTTP) | `2_tools_mcp_rag/code/*_server.py` |
| MCP clients | One agent using tools from many MCP servers at once, plus a hosted MCP (Zapier) | `demo_mcp_client.py`, `mcp_zapier_client.py` |
| Agentic RAG | Retrieval wrapped as a tool, so the agent decides when to search the knowledge base | `rag_server.py`, `nanochat_mcp_server.py`, `rag_agent_langgraph.ipynb` |
| Stateful graphs | LangGraph `StateGraph` with typed state, nodes, edges and conditional routing | `4_langgraph` |
| Memory and persistence | Checkpoints per thread (`MemorySaver`, `SqliteSaver`), editing saved state | `checkpoint_example.py`, `checkpoint_update_state.py` |
| Human in the loop | Static and dynamic interrupts, approve or reject, edit the output, review tool calls before they run | `hitl_*.py`, `*_interrupt*_example.py` |
| Generator and critic loop | One agent writes, another critiques, loop until good, then a human signs off | `4_langgraph/code/outline_generator_case_study` |
| Planner and executor | A planner writes a step plan; an executor carries it out with file, lint, search and LSP tools | `5_advanced_topics/case_study2/agentic_ide_backend_enhanced.py` |
| Crash recovery | Agent "crashes" mid-task and resumes from the last checkpoint on the same thread | `checkpoint_resume_demo.py` |
| Time travel debugging | List every checkpoint of a run and replay from any step | `time_travel_debugging.py`, `checkpoint_inspector.py` |
| Guardrails | Keyword filter, PII redaction, rate limit, risk scoring, human approval for risky tools, final safety check | `5_advanced_topics/demo_code/guardrails_demo.py` |
| Observability | Tracing LLM and RAG calls with LangSmith | `simple_tracing_with_langsmith.py` |
| Local and multimodal models | Ollama and LM Studio clients, image input with LM Studio | `ollama_client.py`, `lms_image_input.py` |

---

## Architecture

### The big picture

```mermaid
flowchart LR
    U[User] --> A[Agent layer<br/>OpenAI Agents SDK / LangChain / LangGraph]
    A -->|OpenAI-compatible API| M[Local LLM<br/>LM Studio or Ollama]
    A -->|function tools| T[Python tools<br/>date, math, files, linter, LSP]
    A -->|MCP stdio / HTTP| S[MCP servers<br/>Math, Weather, RAG, Nanochat, Zapier]
    S --> R[(Chroma vector store<br/>HuggingFace embeddings)]
    A --> C[(Checkpoints<br/>MemorySaver / SQLite)]
    A -.->|traces| L[LangSmith]
    A -.->|interrupt| H[Human reviewer]
```

The same idea repeats in every module: an **agent** sits in the middle, talks to a **model** through an OpenAI-compatible endpoint, and reaches the outside world only through **tools** (plain Python functions or MCP servers). LangGraph adds **state, checkpoints and human pauses** around that loop.

### 1. Router pattern: triage agent with handoffs (OpenAI Agents SDK)

```mermaid
flowchart TD
    Q[User question] --> TR[Triage Agent]
    TR -->|handoff| HT[History Tutor]
    TR -->|handoff| MT[Math Tutor]
    TR -->|handoff| TD[Today Agent]
    TR -->|handoff| CD[Coder Agent]
    TD --> T1[get_todays_date_day_and_time]
    TD --> T2[get_future_date]
```

The triage agent has no tools of its own. It only decides who should answer. The Today Agent follows a multi-step plan: read today's date, work out how many days ahead, then call `get_future_date` (several times for a range like "this weekend").

### 2. Tools over MCP

```mermaid
flowchart LR
    AG[LangChain agent<br/>create_agent] --> MC[MultiServerMCPClient]
    MC -->|stdio| MS[Math server<br/>add, multiply]
    MC -->|streamable HTTP :8000| WS[Weather server<br/>get_weather]
    MC --> RS[RAG server<br/>rag_tool]
    MC --> NS[Nanochat server<br/>rag_tool, summarize_tool]
    RS --> VS[(Chroma)]
    NS --> VS
```

Servers are built with `FastMCP` and `@mcp.tool()`. The client loads tools from several servers at once and hands them to one agent, so the agent can answer "what's 3 + 5 x 12" and "what's the weather in Bengaluru" in the same session.

### 3. RAG pipeline

```mermaid
flowchart LR
    D[PDFs / code / Markdown] --> L[Loaders<br/>PyPDF, Directory, Generic]
    L --> SP[Recursive text splitter<br/>code-aware for Python]
    SP --> E[HuggingFace embeddings]
    E --> V[(Chroma DB)]
    Qy[Query] --> RT[Retriever] --> V
    RT --> P[Prompt template] --> LLM[Local LLM] --> Ans[Answer]
```

There are three ingest flavours: PDFs (`ingest.py`), source code (`ingest_code.py`) and Markdown/MDX docs with cleanup (`ingest_md.py`). The matching `model*.py` files build the retriever and the RAG chain, and the same `do_rag()` is then exposed as an MCP tool.

### 4. Generator, critic and human (LangGraph case study)

```mermaid
flowchart TD
    S([Start]) --> G[Outline generator]
    G --> C[Outline critic]
    C -->|needs work| G
    C -->|good enough| H[Human review]
    H -->|approved| E([End])
    H -->|feedback| G
```

It reads a PowerPoint deck (`UnstructuredPowerPointLoader`), drafts a course outline, has a critic agent score it, loops on revisions, and finally asks a human to approve or give feedback, which goes back into the next draft.

### 5. Agentic IDE backend (capstone)

```mermaid
flowchart TD
    S([START]) --> P[Planner node<br/>numbered plan only, no code]
    P --> X[Executor node<br/>LLM with tools bound]
    X -->|tool_calls| T[ToolNode]
    T --> X
    X -->|no tool calls| E([END])
    X -. state saved every step .-> DB[(SqliteSaver<br/>agentic_ide.db)]
```

Executor tools: `read_file`, `write_file`, `list_files`, `run_linter`, `search_codebase`, `lsp_hover`, `lsp_definition`.

Supporting pieces:
- **CodeContextEngine** scans the workspace and builds an import graph with `networkx`, so `search_codebase` can return related files, not just matching text.
- **LSPHandler** gives the agent IDE-style "go to definition" and "hover" on symbols.
- **Checkpoints in SQLite** make the next three demos possible: crash and resume (`checkpoint_resume_demo.py`), replay from any step (`time_travel_debugging.py`), and inspect the history (`checkpoint_inspector.py`).

### 6. Guardrails pipeline

```mermaid
flowchart LR
    S([START]) --> K[Keyword filter] --> PI[PII filter<br/>redact email/phone] --> RL[Rate limit] --> RA[Risk assessment] --> AG[Agent]
    AG -->|low risk tool| TL[Tools]
    AG -->|high risk tool| HA[Human approval] --> TL
    AG -->|blocked| BL[Blocked reply]
    AG -->|final answer| SC[Safety check]
    TL --> AG
```

Tools have risk levels: `calculator` is safe (and only allows digits and operators); `send_email` and `delete_user` are high risk and must go through human approval. Each stage can raise the `risk_level` up to `blocked`, which short-circuits the run.

---

## What's in each module

| Folder | Topic | Highlights |
|---|---|---|
| `1_overview/` | Agent basics | First agent with `Agent` + `Runner`, function tools, triage router with 4 specialists, agent with memory, Ollama / LM Studio clients, image input, a first RAG bot |
| `2_tools_mcp_rag/` | Tools and MCP | FastMCP servers (Math, Weather, RAG, Nanochat), multi-server MCP client, hosted Zapier MCP, ReAct agent, outline creator using repo summaries as a tool |
| `3_rag/` | Retrieval | PDF, code and Markdown ingestion into Chroma, RAG chains, notebooks on chat history and managing long conversations |
| `4_langgraph/` | Stateful agents | StateGraph basics, checkpoints, updating saved state, static and dynamic interrupts, 3 HITL patterns, outline generator case study with critic loop |
| `5_advanced_topics/` | Production concerns | Agentic IDE backend, crash and resume, time travel debugging, LangSmith tracing, guardrails pipeline, agentic RAG in LangGraph |
| `Demo-Services/` | Side demos | Video frame extraction and quality metrics (NIQE, BRISQUE) for an up-resolution demo |

Each module also has the session slides (PDF) the code goes with.

---

## Technology stack

| Area | Tools (versions from `requirements.txt`) |
|---|---|
| Language | Python 3.10+ |
| Agent frameworks | OpenAI Agents SDK `openai-agents 0.6.1`, LangChain `1.0.5`, LangGraph `1.0.2` |
| State and memory | `langgraph-checkpoint 3.0.1` (MemorySaver), `langgraph-checkpoint-sqlite` (SqliteSaver) |
| Tool protocol | `mcp 1.21.0` (FastMCP), `fastmcp 2.13.0.2`, `langchain-mcp-adapters 0.1.12` |
| Models | Local models through LM Studio (`lmstudio`) or Ollama (`ollama`), OpenAI-compatible client `openai 2.8.1` |
| RAG | `chromadb 1.3.4`, `langchain-chroma`, `sentence-transformers`, HuggingFace embeddings, `unstructured`, PyPDF |
| Code intelligence | `networkx` (import graph), Python `ast`, `multilspy` (LSP client), linter |
| Observability | `langsmith 0.4.41` |
| Search / extras | `langchain-tavily`, `streamlit` |
| ML runtime | `torch`, `transformers` |

---

## Getting started

### 1. Set up Python

```bash
cd genai-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For the agentic IDE case study there are extra requirements (`requirements.txt` and `requirements1.txt` in that folder):

```bash
pip install -r 5_advanced_topics/case_study2/requirements.txt
```

### 2. Start a local model

The code talks to an OpenAI-compatible endpoint. The easiest path:

1. Install **LM Studio**, download a model with good tool calling (the code uses `openai/gpt-oss-20b`), and start the local server. It listens on `http://localhost:1234/v1`.
2. Or use **Ollama** (`ollama pull gpt-oss:20b`) and point the clients at Ollama's OpenAI-compatible endpoint.

Note: some files have a LAN address hard-coded (for example `BASE_URL = "http://192.168.x.x:1234/v1"` in `agentic_ide_backend_enhanced.py`). Change it to `http://localhost:1234/v1` or wherever your model runs.

From the triage demo notes: tool calling works well on `gpt-oss-20b`; smaller models like `gemma-3-12b` may break with the newer Agents SDK.

### 3. Optional keys

Set these only for the demos that need them:

```bash
export OPENAI_API_KEY=...        # Agents SDK; any value works for local models, it just silences tracing warnings
export LANGSMITH_API_KEY=...     # LangSmith tracing demo
export LANGSMITH_TRACING=true
export TAVILY_API_KEY=...        # web search tool
```

The weather MCP server needs an OpenWeatherMap key. Put yours in an environment variable instead of the file.

### 4. Run the demos

Some filenames have spaces (for example `math_server (1).py`), so keep the quotes.

**LangGraph basics, checkpoints and human in the loop** (self-contained, needs the local model only)

```bash
cd 4_langgraph/code
python checkpoint_example.py
python checkpoint_update_state.py
python static_interrupt_example.py
python dynamic_interrupts_example.py
python hitl_approve_reject_pattern.py
python hitl_edit_state_example.py
python hitl_review_tool_calls_example.py
```

**Guardrails**

```bash
cd 5_advanced_topics/demo_code
python guardrails_demo.py
```

It runs a set of test prompts (safe math, PII, high-risk tool calls, blocked keywords) and prints which guardrail fired.

**MCP servers and client**

```bash
cd 2_tools_mcp_rag/code
python "weather_server (1).py"      # terminal 1: streamable HTTP on :8000
python "demo_mcp_client (1).py"     # terminal 2: starts the math server over stdio and uses both
```

The client starts `math_server.py` by that name, so rename or copy `math_server (1).py` to `math_server.py` first.

**RAG**

```bash
cd 3_rag/code
python ingest.py      # build the Chroma DB from your PDFs
python model.py       # ask questions over them
```

**Agentic IDE backend (capstone)**

```bash
cd 5_advanced_topics/case_study2
python demo_driver.py               # planner + executor run, then checkpoint history
python checkpoint_resume_demo.py    # simulated crash, then resume on the same thread
python time_travel_debugging.py     # list checkpoints and replay from a step
python simple_tracing_with_langsmith.py
```

**Notebooks:** open the `.ipynb` files in `3_rag/code`, `4_langgraph/code` and `5_advanced_topics/demo_code` with Jupyter or VS Code.

### Known gaps

Many scripts in modules 1, 2, 3 and the outline case study import helpers from a course package that is not in this repo:

- `core.*` (for example `core.config`, `core.utils.print_dict`, `core.session1_foundations.model_code`)
- `ip_config`
- `keys.my_keys`

To run those, either add a small `core/` package with those helpers, or change the imports to the local files next to them (for example `from model_code import do_rag`). The LangGraph basics, HITL examples, guardrails demo and the agentic IDE backend don't need it.
