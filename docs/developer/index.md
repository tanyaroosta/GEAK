# Developer guide

Documentation for contributors extending GEAK behavior: prompts, tools, and configuration.

| Topic | Description |
|-------|-------------|
| [Architecture & code map (newcomers)](geak_architecture_for_newcomers.md) | **Start here** — end-to-end run flow, core artifacts, module map, where to read first ([中文版](geak_architecture_for_newcomers.zh.md)) |
| [System & instance prompts](prompts.md) | Where prompts live, how YAML merges, Jinja variables |
| [MCP tools](mcp-tools.md) | Adding a FastMCP server under `mcp_tools/`, discovery, debugging |
| [AVO + Supervisor design](avo_design.md) | Minimally-invasive AVO (Agentic Variation Operators) + supervisor on top of GEAK |
| [AVO vs GEAK — slide diagrams](avo_vs_geak.md) | Slide-ready colored Mermaid diagrams contrasting AVO with the standard GEAK round loop (reused vs added, loop comparison) |
| [AVO Execution Model & Control Flow](avo_control_flow_design.md) | Deep-dive: the two-level loop (budget outer loop + bounded agent inner loop), per-step lifecycle, `submit` vs commit gate, exit conditions |
| [AVO Supervisor module design](avo_supervisor_design.md) | Deep-dive: the two-layer (deterministic detector + LLM) anti-stall supervisor |
| [AVO Memory module design](avo_memory_design.md) | Deep-dive: the three-layer (strategy file / working notebook / causal evolution log) bounded cross-step memory |
| [AVO Strategy generation data flow](avo_strategy_dataflow.md) | How `lineage.json`, `attempts.jsonl`, commit log, strategy file & other state are read/written during strategy generation (with code references) |
| [AVO Profiling & Evaluation module design](avo_evaluation_design.md) | Deep-dive: independent verified scoring (per-shape geomean), profiling stages/timeouts, cost guards, commit-gate integration |
| [AVO Multi-Start-Point & Parallel exploration](avo_parallel_start_points_design.md) | **Design draft** (not implemented): start variation steps from multiple commit-history points and explore them concurrently (Diverse Fan-out) to escape local optima |
| [AVO Paper cross-check & improvement roadmap](avo_paper_gap_and_roadmap.md) | Cross-checks GEAK-AVO against the NVIDIA AVO paper (arXiv:2603.24517); deviation map + prioritized improvement roadmap (measurement rigor, continuous memory, diversity, validation) |
| [AVO usage README](../../src/minisweagent/run/avo/README.md) | How to run `geak-avo`: CLI, config, outputs, troubleshooting |

For branching, CI, and reviews, see [Contribution guidelines](contribution_guidelines.md).

For RAG sub-agent internals, see [RAG sub-agent guide](../subagent_guide.md).
