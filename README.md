# <img src="docs/assets/logo.svg" alt="" width="34" align="absmiddle"> Awesome AI Agents [![Awesome](https://awesome.re/badge.svg)](https://awesome.re)

[![License: CC0-1.0](https://img.shields.io/badge/License-CC0_1.0-lightgrey.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24043107.svg)](https://doi.org/10.5281/zenodo.24043107)

> A curated list of AI agent frameworks, tools, platforms, research papers, and resources.

AI Agents are autonomous systems that use LLMs to reason, plan, and take actions. This list tracks the rapidly evolving ecosystem.

**Searchable directory:** [aloth.github.io/awesome-ai-agents](https://aloth.github.io/awesome-ai-agents/) · **Contributing:** Want to add a project? [Open a suggestion](https://github.com/aloth/awesome-ai-agents/issues/new?template=add-project.yml) or [submit a PR](CONTRIBUTING.md) directly.

---

## Contents

- [Frameworks & Libraries](#frameworks--libraries)
- [Platforms & Low-Code](#platforms--low-code)
- [Agent Infrastructure](#agent-infrastructure)
- [Evaluation & Testing](#evaluation--testing)
- [Safety & Governance](#safety--governance)
- [Research Papers](#research-papers)
- [Tutorials & Courses](#tutorials--courses)
- [Use Cases & Case Studies](#use-cases--case-studies)
- [Community](#community)

---

## Frameworks & Libraries

### Multi-Agent Orchestration
- [5dive](https://github.com/5dive-ai/5dive) — Self-hosted runtime where Claude Code, Codex and other CLI agents run as services, share tasks and check each other's work.
- [Aeon](https://github.com/aeonfun/aeon) — Multiply yourself ⭐ Give every idea its own swarm, 24/7. Outwork any company.
- [AG2](https://github.com/ag2ai/ag2) — Successor to AutoGen. Multi-agent framework with improved APIs.
- [Agent Swarm](https://github.com/desplega-ai/agent-swarm) — Multi-agent orchestration for AI coding assistants (Claude Code, Codex, Gemini CLI). Lead/worker coordination with Docker isolation, compounding memory, and Slack/GitHub integration.
- [AgentField](https://github.com/Agent-Field/agentfield) — Open-source control plane that makes AI agents callable as microservices. Routing, coordination, memory, async execution, and cryptographic audit trails. Supports Python, Go, and TypeScript.
- [AgentScope](https://github.com/agentscope-ai/agentscope) — Alibaba's production-ready agent framework with essential abstractions, built-in fine-tuning support, and a visual drag-and-drop interface.
- [Agno](https://github.com/agno-agi/agno) — Programming language for agentic software. Build and manage multi-agent systems at scale.
- [Ailin¹](https://github.com/ailinone/collective-intelligence) — Open-source collective intelligence engine coordinating 100,000+ models through 30+ strategies across 240+ providers, returning one verified answer with a full audit trail.
- [Alook](https://github.com/alookai/alook) — Open-source group chat where people and coding agents collaborate in shared rooms.
- [CAMEL](https://github.com/camel-ai/camel) — Communicative agents for role-playing and multi-agent cooperation. First LLM multi-agent framework.
- [CopilotKit](https://github.com/CopilotKit/CopilotKit) — Frontend stack for building agent-powered apps with Generative UI. React, Angular, and mobile support; creators of the AG-UI Protocol (adopted by Google, LangChain, AWS, Microsoft, Mastra, and PydanticAI). MIT.
- [CrewAI](https://github.com/crewAIInc/crewAI) — Role-based multi-agent framework. Agents with roles, goals, and backstories.
- [Cumora](https://github.com/yetone/cumora) — Cross-platform team chat where AI agents are first-class teammates alongside humans: same roster, DMs, group rooms, Kanban board, and calendar. Agents keep personas and memory, claim work, send and receive real email, and coordinate without colliding (a server-side freshness gate holds stale replies until the agent has seen newer messages). Run agents in Cumora's cloud or bring your own (Claude Code, Codex, Grok Build, Cursor Agent, OpenCode, pi, Gemini CLI, Qwen Code) via a local daemon. Desktop, web, and iOS beta. MIT.
- [DeerFlow](https://github.com/bytedance/deer-flow) — ByteDance's open-source long-horizon SuperAgent harness. Orchestrates sub-agents, sandboxes, memory, tools, and skills for tasks spanning minutes to hours. Hit #1 GitHub Trending with v2.0 (Feb 2026).
- [dimos](https://github.com/dimensionalOS/dimos) — Agentic operating system for physical space. Build multi-agent systems that control humanoids, quadrupeds, drones, and other hardware via natural language.
- [Evo Agents](https://github.com/maycuatroi1/evo-agents) — Self-hosted hub where coding agents share a project graph and workers verify plan steps in isolated Git worktrees.
- [firstmate](https://github.com/kunchenguid/firstmate) — Agent distro for running a crew of coding agents. You talk to one "first mate" that spawns autonomous workers, gives each a clean git worktree, supervises them to completion, and hands back PRs or approved local merges. Nothing to install: the cloned repo (AGENTS.md, skills, helper scripts) runs inside Claude Code, Codex, Pi, OpenCode, Grok, or Cursor Agent CLI, with every worker visible in a tmux, Herdr, or Zellij pane. MIT.
- [Google Agent Development Kit (ADK)](https://github.com/google/adk-python) — Google's open-source, code-first Python framework for building multi-agent systems with A2A support.
- [Harmonist](https://github.com/GammaLabTechnologies/harmonist) — Portable AI agent orchestration with mechanical protocol enforcement. 186 agents, zero runtime dependencies.
- [LangGraph](https://github.com/langchain-ai/langgraph) — Stateful agent workflows as graphs. Part of the LangChain ecosystem.
- [LightAgent](https://github.com/wanxingai/LightAgent) — Lightweight Python agent framework with tools, memory, MCP/SSE, Skills, workflows, and LightSwarm.
- [Locus](https://github.com/oracle/locus) — Oracle's Python SDK for multi-agent workflows (graph, swarm, handoff, A2A), where every consequential tool call passes a policy gate first.
- [LumiBot](https://github.com/Lumiwealth/lumibot) — Python framework for AI trading agents where research agents hand findings to one trading agent across backtests and live trading on 12 brokers.
- [Mainplane](https://github.com/mainplane-ai/mainplane) — Lets you orchestrate bots with your own subscriptions, run them on your own machines, and access them on your desktop and mobile devices.
- [Markus](https://github.com/markus-global/markus) — Open-source AI workforce platform for building and running teams of AI agents.
- [Mastra](https://github.com/mastra-ai/mastra) — TypeScript-first AI agent framework with workflows, RAG, and integrations.
- [MetaGPT](https://github.com/FoundationAgents/MetaGPT) — Multi-agent framework that mimics a software company with roles (PM, architect, engineer).
- [Microsoft Agent Framework](https://github.com/microsoft/agent-framework) — Framework for building, orchestrating and deploying multi-agent workflows (Python + .NET).
- [MiroFish](https://github.com/666ghj/MiroFish) — Concise and universal swarm intelligence engine for forecasting and prediction. Upload seed material, describe goals in natural language, get a detailed prediction report and an interactive simulation.
- [Octochains](https://github.com/ahmadvh/octochains) — Parallel isolated multi-agent reasoning with centralized  aggregation for high-stakes decision-making.
- [Omega](https://github.com/future-agi/omega) — TypeScript framework for coordinating long-running agent teams around shared goals, tools, and memory.
- [Omnigent](https://github.com/omnigent-ai/omnigent) — Open-source meta-harness that orchestrates Claude Code, Codex, Cursor, OpenCode, Hermes, and Pi under one policy/sandboxing layer. Cloud sandboxes (Modal, Daytona, E2B, Kubernetes, Databricks), live multi-device session sharing, and YAML-defined sub-agents. Apache-2.0.
- [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) — OpenAI's production framework for multi-agent orchestration with handoffs and guardrails.
- [Orchestrator](https://github.com/OrchestratorInc/agent-orchestrator) — Open-source desktop app that runs Claude Code, Codex and 35+ other coding agents in parallel git worktrees, routing CI failures back to them.
- [Orkas](https://github.com/Orkas-AI/Orkas) — Open-source desktop workspace for coordinating specialist AI agents in parallel or sequence.
- [Paperclip](https://github.com/paperclipai/paperclip) — Open-source, self-hosted control plane for running teams of AI agents like a company. Node.js server and React UI with a mixed human/agent org chart, goal-linked tasks, heartbeat scheduling, per-agent budgets, and approval gates. Bring your own agents (OpenClaw, Claude Code, Codex, Cursor, Gemini CLI, OpenCode, Pi, Hermes). 95K+ stars, MIT.
- [Plex AI](https://github.com/pnetcloud/plex-ai) — Configures specialist roles, per-role model profiles, and task handoffs for Codex, Claude Code, and Antigravity.
- [QM](https://github.com/yc-software/qm) — Y Combinator's open-source multiplayer agent harness for companies. Personal and shared scopes, Slack + web UI, org-level policy/security posture, shared skills, crons, and durable sandboxes. Pluggable coding loops (Pi, OpenCode, Codex, Claude Code). MIT.
- [Raven](https://github.com/EverMind-AI/Raven) — Harness of harnesses: plans tasks as DAGs and delegates them to built-in and third-party agents.
- [RocketRide](https://github.com/rocketride-org/rocketride-server) — Open source AI meta-harness for companies and pro-builders building durable AI agents at production scale.
- [Ruflo](https://github.com/ruvnet/ruflo) — Agent orchestration platform optimized for Claude. Features self-learning swarms, distributed intelligence, RAG integration, and native Claude Code/Codex integration. Formerly claude-flow.
- [Seira](https://github.com/seira-bot/seira) — Open-source desktop app that runs Claude Code, Codex, Gemini and other AI engines as one team of bots, with approval before risky steps.
- [Semantic Kernel](https://github.com/microsoft/semantic-kernel) — Microsoft's SDK for AI orchestration. Plugins, planners, and memory.
- [Sno Station](https://github.com/sno-ai/sno-station) — Runs Codex, Claude Code, Cursor and OpenClaw as one team: handoff at usage limits, cross-review.
- [SoduWork](https://github.com/mdiri-ai/SoduWork) — Self-hosted multi-harness engine for teams: one agent harness (Pi, OpenCode, Codex, Qwen Code) does the work, another reviews it against acceptance criteria. MIT.
- [Strands Agents](https://github.com/strands-agents/harness-sdk) — AWS's model-driven, open-source SDK for building production AI agents in Python and TypeScript. Any model, any cloud, with MCP support and 23M+ monthly PyPI downloads. Apache-2.0.


### Single Agent
- [Claude Agent SDK](https://github.com/anthropics/claude-agent-sdk-python) — Anthropic's production SDK for building AI agents powered by Claude. Stateful sessions, tool execution, sandboxing, and streaming. Available in Python and [TypeScript](https://github.com/anthropics/claude-agent-sdk-typescript).
- [CUGA](https://github.com/cuga-project/cuga-agent) — IBM Research generalist agent for API and web tasks, with policies and human approval.
- [GenericAgent](https://github.com/lsdefine/GenericAgent) — Self-evolving agent that grows its own skill tree from ~3K lines of seed code. 9 atomic tools for full system control (browser, terminal, filesystem, screen vision) with automatic skill crystallization.
- [Haystack](https://github.com/deepset-ai/haystack) — End-to-end NLP framework with agent pipelines.
- [Instructor](https://github.com/567-labs/instructor) — Structured output from LLMs. Essential for reliable tool use.
- [LangChain](https://github.com/langchain-ai/langchain) — The most popular LLM application framework. Agents, chains, tools.
- [LangChain Deep Agents](https://github.com/langchain-ai/deepagents) — LangChain's batteries-included, opinionated agent harness built on LangGraph. Filesystem, sub-agent spawning, todo tracking, and skills bundled in; extend or replace any piece. Model-agnostic, MIT. Also available as [Deep Agents.js](https://github.com/langchain-ai/deepagentsjs).
- [LlamaIndex](https://github.com/run-llama/llama_index) — Data framework for LLM apps. Strong RAG and data agent support.
- [PydanticAI](https://github.com/pydantic/pydantic-ai) — GenAI agent framework, the Pydantic way. Type-safe and production-ready.
- [smolagents](https://github.com/huggingface/smolagents) — Hugging Face's lightweight agent library. ~1,000 lines of focused code, easy to understand and extend.
- [TrueForge](https://github.com/truefoundry/trueforge) — Open-source agent harness: the runtime layer that turns any LLM into a working agent. Model-agnostic loop, tool registry, and session state for production deployments. MIT.

### Code Agents
- [Aider](https://github.com/Aider-AI/aider) — AI pair programming in the terminal.
- [AndCode](https://github.com/yuga-hashimoto/and-code) — Native Android GUI for running Claude Code, OpenCode, OpenAI Codex, and Google Antigravity locally on-device without a PC.
- [Atomic Agent](https://github.com/AtomicBot-ai/atomic-agent) — Local-first CLI and TUI coding agent that runs open-weight models entirely on your machine. MIT.
- [Claude Code](https://docs.anthropic.com/en/docs/claude-code) — Anthropic's agentic coding tool. Terminal-based, strong at complex refactors and multi-file changes.
- [CodeAF](https://github.com/Agent-Field/CodeAF) — Open-source terminal coding agent in one Go binary that works with any model and runs parallel tasks in isolated copies of the repository. Apache-2.0.
- [CodeNomad](https://github.com/NeuralNomadsAI/CodeNomad) — Native Rust and Rune workspace for OpenCode V2 across desktop, web, and mobile with parallel Git worktrees, multi-agent Missions, and paired HTTPS remote access.
- [Codex](https://openai.com/index/introducing-codex/) — OpenAI's cloud-based coding agent. Runs tasks in sandboxed environments, integrates with GitHub.
- [Cursor](https://cursor.sh/) — AI-first code editor with agent capabilities.
- [dcode](https://docs.langchain.com/oss/deepagents/code/overview) — Open-source terminal coding agent by LangChain. Model-agnostic with persistent memory and sandboxing.
- [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) — DeepSeek's plugin-first, provider-agnostic agent harness ("everything is a plugin"). Inference, tools, sessions, agent loop, sandbox, and web UI are all swappable modules. Works with DeepSeek, Anthropic, OpenAI, Bedrock, Vertex, Azure, and OpenAI-compatible endpoints. MIT, developer preview.
- [Devin](https://devin.ai/) — Cognition's autonomous software engineer. Full environment with browser, editor, and terminal.
- [dsh-superagent](https://github.com/deepseek-ai/dsh-superagent-prototype) — DeepSeek's research prototype of a proactive coding agent for one GitHub repository, packaged for DeepSeek Harness. MIT.
- [Freehand](https://github.com/microsoft/FreeHand) — Microsoft's minimalist coding agent harness giving frontier models one bash tool, self-edited context, and a cost/time meter. MIT.
- [fx](https://github.com/vercel-labs/fx) — Vercel Labs' tiny native coding agent CLI written in Zig. Model-agnostic (AI Gateway, ChatGPT or Grok subscriptions, or any OpenAI-compatible endpoint such as Ollama), shell-style inline output that keeps your scrollback, one-shot `fx ask` for scripts, and embeddable via the libfx WebAssembly SDK or the Agent Client Protocol (ACP). Skills, MCP, and subagents. Apache-2.0, experimental.
- [Gemini CLI](https://github.com/google-gemini/gemini-cli) — Open-source AI agent bringing Gemini directly into your terminal.
- [GitHub Copilot](https://github.com/features/copilot) — AI pair programmer with agent mode for multi-file edits, terminal commands, and autonomous task execution.
- [Goose](https://github.com/aaif-goose/goose) — Block's open-source extensible AI agent for full-cycle development. Desktop app, CLI, and API with native MCP support, 70+ extensions, and LLM-agnostic design. Now under the Linux Foundation's Agentic AI Foundation (AAIF).
- [Grok Build](https://github.com/xai-org/grok-build) — xAI's terminal-based coding agent CLI/TUI, synced from the SpaceXAI monorepo. Full-screen, mouse-interactive, understands the codebase, executes shell commands, supports headless/CI use and editor embedding via the Agent Client Protocol (ACP). Apache-2.0.
- [herdr](https://github.com/herdrdev/herdr) — Terminal workspace runtime for coding agents. Runs Claude Code, Codex, Cursor, OpenCode, and others in panes that keep running through client detach or a dropped SSH connection and restore their layout after a restart; marks each pane working, blocked, or idle; combines local and SSH machines in one window; and exposes a CLI/socket API so agents can spawn panes and prompt each other. Single Rust binary, 40K+ stars, Apache-2.0.
- [Kimi Code CLI](https://github.com/MoonshotAI/kimi-code) — Moonshot AI's single-binary terminal coding agent, successor to Kimi CLI. Video input for reviewing screen recordings, AI-native MCP configuration, built-in coder/explore/plan subagents, lifecycle hooks, and Agent Client Protocol (ACP) support for Zed/JetBrains. MIT.
- [Kiro](https://kiro.dev/) — AWS's spec-driven AI coding IDE. Three-phase Specify, Plan, Execute workflow.
- [MiMoCode](https://github.com/XiaomiMiMo/MiMo-Code) — Xiaomi's open-source terminal-native AI coding agent with cross-session persistent memory, subagent orchestration, and self-improvement via `/dream` and `/distill` commands. Fork of OpenCode with SQLite FTS5 memory, task trees, and multi-agent compose mode. 12K+ stars, MIT.
- [mini-coding-agent](https://github.com/rasbt/mini-coding-agent) — Sebastian Raschka's minimal, readable Python coding agent harness. Explains the core components of coding agents in a small, hackable codebase.
- [Muxflow](https://github.com/gal064/muxflow) — Remote-first tmux IDE for coding agents, with desktop and Android notifications, voice replies, and screenshot paste over SSH.
- [Octomind](https://github.com/muvon/octomind) — Open-source CLI coding agent with multiple model providers, MCP tools, and background execution.
- [OMK](https://github.com/dmae97/omk) — Open-source multi-agent coding CLI; switch models mid-session, finish goals when tests pass.
- [Open SWE](https://github.com/langchain-ai/open-swe) — LangChain's open-source async cloud coding agent. Connects to GitHub repos, delegates tasks from issues via Slack or Linear.
- [OpenBitFun](https://github.com/openBitFun/OpenBitFun) — Cross-platform desktop agent for coding, Git, browser, terminal, and remote workspaces.
- [OpenClacky](https://github.com/clacky-ai/openclacky) — Token-efficient open-source AI coding agent with prompt caching, 16 core tools, and skill extensions. MIT.
- [OpenCode](https://github.com/anomalyco/opencode) — Open-source AI coding agent. Works in terminal, IDE, or desktop with any LLM.
- [OpenHands](https://github.com/OpenHands/OpenHands) — AI software development agent (formerly OpenDevin).
- [OpenHands Software Agent SDK](https://github.com/OpenHands/software-agent-sdk) — Modular Python SDK for building code agents. Local or ephemeral workspaces, composable tools, powers OpenHands CLI and Cloud.
- [Orbi](https://github.com/orbi-build/orbi) — Takes a labeled GitHub issue to a reviewed pull request, merges only what a separate review session approved, and cuts the tagged release. AGPL-3.0.
- [Orca](https://github.com/stablyai/orca) — Open-source desktop agent IDE that runs 30+ coding agents (Claude Code, Codex, OpenCode, etc.) side by side in isolated git worktrees. Terminal splits, embedded Chromium, SSH remotes, and GitHub/Linear integration. YC-backed, MIT.
- [pi](https://github.com/earendil-works/pi) — AI agent toolkit bundling a unified LLM API, agent loop, TUI, and coding agent CLI in one package. 91K+ stars, MIT.
- [Prime Agent](https://github.com/PrimeIntellect-ai/prime-agent) — Prime Intellect's self-improving RLM agent for coding workflows and long-horizon autonomous tasks. MIT.
- [Proliferate](https://proliferate.com/) — Open-source local and cloud agent IDE with parallel workspaces, subagents, plugins, and MCP.
- [Qwen Code](https://github.com/QwenLM/qwen-code) — Alibaba's open-source terminal-native AI coding agent. Powered by Qwen models with MCP support, 25K+ stars, and Apache-2.0 license.
- [Reformed Agent](https://github.com/yungSNAT/reformed-agent) — MIT-licensed Rust coding agent with CLI, Ratatui TUI, Tauri v2 desktop app, MCP, ACP and chat gateway.
- [SWE-agent](https://github.com/SWE-agent/SWE-agent) — Princeton's software engineering agent.
- [Windsurf](https://windsurf.com/) — AI-native IDE by Codeium with agentic Cascade flows.
- [ZCode](https://github.com/zai-org/ZCode) — Z.ai's open-source AI coding workspace with desktop, browser, and terminal (TUI) interfaces around one agent CLI and runtime. Apache-2.0.

### Personal AI Agents
- [Hermes Agent](https://github.com/NousResearch/hermes-agent) — Nous Research's open-source self-improving personal AI agent. Closed learning loop, multi-platform gateway (Telegram, Discord, Slack, WhatsApp, Signal), MCP integration, and cron scheduling.
- [Mercury Agent](https://github.com/cosmicstack-labs/mercury-agent) — Soul-driven personal AI agent with permission-hardened tools, token budgets, and multi-channel access (CLI or Telegram). MIT.
- [Mika](https://github.com/wangzan101/Mika) — On-device Android agent that operates apps and the web on a hidden background screen while you keep using the phone. Apache-2.0.
- [nanobot](https://github.com/HKUDS/nanobot) — HKU Data Science Lab's ultra-lightweight personal AI agent. Keeps the core small and readable while shipping a full workbench: WebUI, sustained goals, MCP, image generation, multi-channel (Telegram, Signal, Matrix), and multi-provider model routing. Released v0.2.1 (June 2026).
- [Octop](https://github.com/TencentCloud/Octop) — Tencent Cloud's self-hosted, multi-user AI assistant for households and small teams. Each user gets a personal team of specialist agents behind one process: web dashboard, CLI, desktop apps, cron, and IM channels (Telegram, Discord, Feishu, DingTalk, WeChat, WeCom, QQ). MCP connectors, ACP delegation to Claude Code or OpenCode, tool approval, shell guardrails, and PII redaction. MIT, beta.
- [Off Grid AI Desktop](https://github.com/off-grid-ai/OGAD) — On-device personal AI assistant for macOS, Windows and Linux that chats with local models, calls MCP tools and serves an OpenAI-compatible API. AGPL-3.0.
- [OneBox](https://github.com/wangzhishou/OneBox) — Open-source Android personal AI agent driving 90+ in-app tools via natural language. Apache-2.0.
- [OpenClaw](https://github.com/openclaw/openclaw) — Open-source personal AI agent with tool use, browser control, messaging integration, and persistent memory.
- [OpenHuman](https://github.com/tinyhumansai/openhuman) — Local-first personal AI agent with 118 OAuth integrations, hierarchical memory tree, and TokenJuice compression. Runs entirely on-device.
- [QwenPaw](https://github.com/agentscope-ai/QwenPaw) — Alibaba's Qwen-powered personal AI agent workstation. Local or cloud deployment, multi-agent collaboration with sub-agent spawning, extensible skill system, and broad channel support (DingTalk, Feishu, WeChat, Discord, Telegram). MIT.
- [Taskuary](https://github.com/ldbumble/taskuary) — Local-first workspace where agents turn email, chats, and tickets into tasks, investigate requests, and draft replies for review.
- [Trustclaw](https://github.com/ComposioHQ/trustclaw) — ComposioHQ's self-hostable personal AI agent with vector memory, native Composio tool integrations, and a Telegram front-end. MIT.

### Browser Agents
- [agent-browser](https://github.com/vercel-labs/agent-browser) — Vercel Labs' native Rust browser automation CLI for AI agents. Accessibility-tree snapshots with stable `@ref` targets, traditional selectors, annotated screenshots, and clicks that fail early when a banner or modal covers the target. Installs via npm, Homebrew, or Cargo; no Playwright or Node.js needed at runtime. Apache-2.0.
- [ARTEMIS](https://github.com/google/artemis) — Google's natural-language Android automation agent that drives real phones like a human. Observe-and-act loop with element, coordinate, and visual targeting; native MCP server so Claude Code, Codex, Cursor, or Antigravity can run device tests and collect Logcat and screenshots. Reports 99%+ on AndroidWorld. Apache-2.0.
- [Browser Use](https://github.com/browser-use/browser-use) — Control browsers with AI agents. Most popular browser automation framework.
- [BrowserOS](https://github.com/browseros-ai/BrowserOS) — Open-source agentic browser and alternative to ChatGPT Atlas, Perplexity Comet, and Dia. Runs agents locally against your own browsing session. AGPL-3.0.
- [BrowserSkill](https://github.com/Tencent/BrowserSkill) — Tencent's CLI and browser extension that lets AI agents drive your real, logged-in browser without interrupting your work. Works with any shell-capable agent (Claude Code, Codex, Cursor, OpenClaw). MIT.
- [Chrome DevTools MCP](https://github.com/ChromeDevTools/chrome-devtools-mcp) — Chrome DevTools team's MCP server and CLI that lets coding agents (Claude Code, Cursor, Copilot, Antigravity) drive and inspect a live Chrome: performance traces with actionable insights, network and console inspection with source-mapped stack traces, screenshots, and Puppeteer-backed automation that waits for action results. Usage statistics are on by default (`--no-usage-statistics` to opt out). Apache-2.0.
- [Moli](https://github.com/lexmount/moli) — Production-ready headless browser for AI agents, built in Rust. On-demand layout and rendering keep a full browser runtime at a light resource footprint; drive it via CLI, CDP, WebDriver Classic, or WebDriver BiDi on Linux, macOS, and Windows. Apache-2.0.
- [Playwright MCP](https://github.com/microsoft/playwright-mcp) — Microsoft's MCP server for browser automation with Playwright.
- [Stagehand](https://github.com/browserbase/stagehand) — AI-powered browser automation framework by Browserbase.

### Research Agents
- [autoresearch](https://github.com/karpathy/autoresearch) — Andrej Karpathy's open-source framework for running AI agents that autonomously conduct research on single-GPU model training experiments overnight.
- [GPT Researcher](https://github.com/assafelovic/gpt-researcher) — Autonomous agent for deep research on any topic using any LLM.
- [OpenResearch](https://github.com/alphaXiv/OpenResearch) — alphaXiv's local-first harness and desktop workspace that turns coding agents (Claude Code, Codex, OpenCode, Cursor, Antigravity) into research agents. Literature search across alphaXiv, bioRxiv, and PubMed; experiments on local or remote compute (SSH, Slurm, Kubernetes, Modal, Ray, Hugging Face Jobs); and a local SQL record of every experiment so agents can learn from past runs. MIT.
- [Vane](https://github.com/ItzCrazyKns/Vane) — Formerly Perplexica. Open-source AI-powered answering engine (Perplexity alternative).

## Platforms & Low-Code

- [Activepieces](https://github.com/activepieces/activepieces) — Open-source AI workflow automation with 400+ MCP servers for agents.
- [Agent Barn](https://github.com/aai-labs/agent-barn) — Open-source (Apache-2.0) control plane for AI agents on Kubernetes, connecting teams via Slack, Teams, Telegram, Discord, or email with full audit and cost tracking.
- [Amazon Bedrock Agents](https://aws.amazon.com/bedrock/agents/) — AWS managed agent service.
- [Anthropic Claude + Tool Use](https://docs.anthropic.com/en/docs/build-with-claude/tool-use) — Claude's function calling and agent capabilities.
- [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) — All-in-one desktop & Docker AI app with built-in RAG, agents, and MCP.
- [Azure AI Foundry](https://ai.azure.com/) — Full-stack AI platform with agent capabilities.
- [Claude Managed Agents](https://platform.claude.com/docs/en/managed-agents/overview) — Anthropic's hosted agent execution environment (public beta, April 2026). Stateful sessions, built-in sandboxing, and tool execution without managing your own infrastructure.
- [Composio](https://github.com/ComposioHQ/composio) — 1000+ toolkits, auth management, and sandboxed workbench for AI agents.
- [Dify](https://github.com/langgenius/dify) — Open-source LLMOps platform with visual agent builder.
- [Google Gemini Enterprise Agent Platform](https://cloud.google.com/products/gemini-enterprise-agent-platform) — Google Cloud's agent development platform (formerly Vertex AI Agent Builder).
- [Kwant](https://github.com/alexsergivan/kwant) — Open-source, self-hosted team of AI agents in one Rust binary with spaces, local models, @mention handoffs and approvals.
- [LazyMind](https://github.com/LazyAGI/LazyMind) — Self-hosted skill runtime for workflows with persisted state and artifacts.
- [Manor AI](https://github.com/manor-os/manor-ai) — Self-hosted workspace where AI agents run business tasks against a team's documents and tools, pausing for human approval before sensitive actions.
- [MaxKB](https://github.com/1Panel-dev/MaxKB) — Open-source platform for building enterprise-grade agents.
- [Microsoft Copilot Studio](https://copilotstudio.microsoft.com/) — Low-code agent builder. Integrates with M365, Dynamics, Power Platform.
- [n8n](https://n8n.io/) — Workflow automation with native AI agent capabilities and MCP support.
- [Open Design](https://github.com/nexu-io/open-design) — Open-source vibe design workspace where your coding agent becomes the design engine. Prototypes, landing pages, dashboards, slides, images, and video with HTML/PDF/PPTX/MP4 export. Supports Claude Code, Codex, Cursor, Gemini, OpenCode, and 20+ CLIs. Apache-2.0.
- [OpenAI Assistants API](https://platform.openai.com/docs/assistants/overview) — OpenAI's managed agent platform with tools and retrieval.
- [OpenBot](https://github.com/CopilotKit/OpenBot) — CopilotKit's self-hosted platform for AI coworkers that each get their own containerized computer — a real browser with its own logins, files, and only the tools you grant. Every tool call routes through one gateway that decides and audits it before acting. Built on the AG-UI protocol, so LangGraph, Mastra, CrewAI, PydanticAI, and Google ADK agents plug in unchanged. MIT, alpha.
- [OpenConnector](https://github.com/oomol-lab/open-connector) — Open-source connector and auth gateway for AI agents, an alternative to Pipedream and Composio. Connect user app accounts once, then expose 1,000+ providers and 10,000+ prebuilt Actions via SDK, CLI, MCP, HTTP, and OpenAPI. Self-host on Docker/Node with SQLite or Postgres, or use the hosted runtime. Apache-2.0.
- [OpenWork](https://github.com/different-ai/openwork) — OpenWork gives teams an open-source desktop, cloud, and CLI workplace for AI agents, shared skills, live artifacts, and MCP connectors with any model provider.
- [Relevance AI](https://relevanceai.com/) — No-code AI agent platform.
- [Trigger.dev](https://github.com/triggerdotdev/trigger.dev) — Build and deploy fully-managed AI agents and workflows.
- [Viglet Turing ES](https://github.com/openviglet/turing) — Open-source enterprise-search platform with RAG chat and AI agents over your own content; faceted/hybrid search on a pluggable Solr/Elasticsearch/Lucene backend. Self-hostable, Apache-2.0.

## Agent Infrastructure

### Tool Protocols
- [Agent2Agent Protocol (A2A)](https://github.com/a2aproject/A2A) — Google's open protocol for agent-to-agent communication and discovery. Linux Foundation project.
- [Context7](https://github.com/upstash/context7) — MCP server for up-to-date code documentation for LLMs.
- [FastMCP](https://github.com/PrefectHQ/fastmcp) — The fast, Pythonic way to build MCP servers and clients. The standard framework underlying much of the official Python MCP SDK, with auth, deployment, and testing tooling built in.
- [Git-Native Agent Protocol (GNAP)](https://github.com/farol-team/gnap) — Serverless protocol for coordinating AI agent teams via 4 JSON files in a shared git repo (agents, tasks, runs, messages). No database, no vendor lock-in — any agent that can git push can participate. MIT.
- [GitHub MCP Server](https://github.com/github/github-mcp-server) — GitHub's official MCP server for AI agents.
- [mcpfs](https://github.com/openai/mcpfs) — OpenAI's Rust developer demo mounting MCP servers as a read-only Linux FUSE or virtio-fs filesystem with shell-runnable tools. Apache-2.0.
- [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) — Anthropic's standard for connecting AI to tools and data.
- [OpenAI Function Calling](https://platform.openai.com/docs/guides/function-calling) — De facto standard for LLM tool use.


### Agent Skills & Tools
- [9RouterX](https://github.com/yanstd888/9routerx) — Single-binary Go self-hosted LLM gateway and token saver with an embedded dashboard and OpenAI/Anthropic-compatible routing across 416 provider entries. MIT.
- [a7S Builder](https://github.com/A7s-AI/a7s-builder) — Wish-driven, agent-native SaaS starter and `START.md` playbook enabling coding agents to build and deploy full-stack AI products on Cloudflare Workers. MIT.
- [addyosmani/agent-skills](https://github.com/addyosmani/agent-skills) — Addy Osmani's production-grade engineering skills for coding agents, mapped to the development lifecycle through 9 slash commands (`/spec`, `/plan`, `/build`, `/test`, `/review`, `/ship`). Skills also auto-activate by task; installs into 70+ agents via the open skills CLI. MIT.
- [AlphaSift](https://github.com/ZhuLinsen/alphasift) — Multi-market quantitative stock screener CLI and 14-tool read-only MCP server with no-lookahead walk-forward / T+N pattern verification. Apache-2.0.
- [CADground](https://github.com/flatlogic/cadground) — Open-source 3D agent harness that gives AI agents navigation, measurement and editable CAD tools for real-world scans.
- [Clipy](https://github.com/clipy-recorder/clipy) — Screen recorder that gives coding agents transcripts and screenshots from narrated workflows and bug reports.
- [CocoIndex Code](https://github.com/cocoindex-io/cocoindex-code) — AST-based semantic code search CLI for coding agents, with tree-sitter chunking, incremental re-indexing, local or cloud embeddings, and a skill and MCP server. Apache-2.0.
- [code-review-graph](https://github.com/tirth8205/code-review-graph) — Local-first code intelligence graph for MCP and CLI. Builds a persistent Tree-sitter map of the codebase so coding agents read only the "blast radius" of a change, with benchmarked ~82x median token reduction on review tasks across 30+ languages. Auto-configures Claude Code, Codex, Cursor, Gemini CLI, Kiro, and Copilot. MIT.
- [codegraph](https://github.com/colbymchenry/codegraph) — Pre-indexed code knowledge graph for coding agents (Claude Code, Codex, Cursor, Gemini CLI). Fewer tokens, fewer tool calls, 100% local.
- [dotnet/skills](https://github.com/dotnet/skills) — Microsoft .NET team's curated skills and custom agents for AI coding agents. Core .NET, EF data access, diagnostics, MSBuild, and NuGet plugins.
- [earshot](https://github.com/Leonxlnx/earshot) — Lets coding agents generate sound effects from text descriptions and analyze audio locally via CLI or MCP.
- [ECC](https://github.com/affaan-m/ECC) — Agent harness performance system for Claude Code, Cursor, Codex, OpenCode, Gemini, and Zed. Ships 63 specialized agents, 251 skills, continuous learning with session memory hooks, and AgentShield security hardening. MIT.
- [Elephant-Goldfish Model (EGM)](https://github.com/google/elephant-goldfish-model) — Google's open-source skills plugin for spec-first design with coding agents: a deep-context "elephant" agent drafts the specification, zero-context "goldfish" subagents review it to expose unstated assumptions. Plugins for Claude Code, Codex, and Antigravity. Apache-2.0.
- [Fast Anything](https://github.com/EL4CTEO/fast-anything) — Profiles commands and tests optimizations in a private copy, showing coding agents the diff, runtime savings, and memory costs.
- [Firecrawl MCP Server](https://github.com/firecrawl/firecrawl-mcp-server) — Official MCP server that gives AI agents Firecrawl search, scrape, crawl, and browser interaction, plus data providers in Firecrawl Alexandria.
- [firecrawl/skills](https://github.com/firecrawl/skills) — Official Firecrawl agent skills for search, scrape, crawl, and Firecrawl Alexandria workflows, packaged as plugins for Claude Code, Cursor, and OpenAI Codex.
- [Folio](https://github.com/evergreen-it-dev/folio) — Self-hosted team wiki with pages as plain Markdown files in Git and a built-in MCP server for Claude Code, Codex, and Cursor. MIT.
- [Free LLM API Hub](https://github.com/pacocartones/free-llm-api-hub) — Dated, sourced dataset of free-tier LLM APIs with an MCP server that lets agents search providers, check freshness and get OpenAI-client configs.
- [Google Agents CLI](https://github.com/google/agents-cli) — CLI and skill pack that turns any coding assistant (Claude Code, Codex, Gemini CLI, Cursor) into an expert at creating, evaluating, and deploying AI agents on Google Cloud.
- [Graft](https://github.com/trailhq/Trail-Code) — Open-source context layer that builds a code knowledge graph so coding agents read only the blast radius of a change. Nanonets reports 46% fewer tool calls, 42% token savings, and +12 points correctness against cold Claude Code. MCP server, `graft grep`/`graft map`/`graft viz` CLI, monorepo support, and a PR blast-radius review GitHub App. MIT.
- [Graphify](https://github.com/Graphify-Labs/graphify) — `/graphify` skill and CLI that maps a codebase plus its docs, SQL schemas, PDFs, and media into a queryable knowledge graph, so coding agents query paths and concepts instead of grepping. Code is parsed locally with tree-sitter (no LLM, no vector store), and every edge is tagged `EXTRACTED` or `INFERRED`. Works with Claude Code, Codex, Cursor, Gemini CLI, Copilot, and 20+ more; optional MCP server. Apache-2.0.
- [gstack](https://github.com/garrytan/gstack) — Open-source review, QA, and shipping skills for Claude Code, Codex CLI, and other coding agents with destructive-command guards and evidence-backed pull requests. MIT.
- [HyperFrames](https://github.com/heygen-com/hyperframes) — HeyGen's open-source agent skills and CLI that let coding agents write videos as HTML and render them to MP4. Apache-2.0.
- [iart-ai/motion-skills](https://github.com/iart-ai/motion-skills) — Open-source agent skills that teach coding agents to make motion graphics, kinetic typography, data-viz, explainers and short-form video. MIT.
- [LintLang](https://github.com/hermes-labs-ai/lintlang) — Deterministic CLI and CI linter for agent instructions, skills and MCP tool definitions that flags unbounded retries, vague tool descriptions and schema gaps.
- [Lynote AI Study Agent](https://github.com/lynote-ai/ai-study-agent/tree/main/skills/ai-tutor) — A tutor skill with table-driven permissions, source-grounded quizzes and a scripted model-behavior benchmark.
- [NotFair](https://github.com/nowork-studio/notfair-plugin) — Open-source Claude Code agent skills for SEO and paid ads, connecting to live data via Google Ads MCP, Meta Ads MCP, Google Search Console MCP, and Google Analytics (GA4) MCP.
- [npmscan](https://github.com/salemalem/npmscan-mcp-plugin) — Agent plugin and MCP server that checks npm packages for malware and vulnerabilities before install.
- [Oh My Android](https://github.com/ateymoori/oh-my-android) — Native macOS control panel for the Android Emulator with a built-in MCP server, so coding agents can see and drive emulators. MIT.
- [Oh My Hermes](https://github.com/rlaope/oh-my-hermes) — Hermes Agent workflow plugin with project memory and task-specific model and reasoning routing.
- [olcli](https://github.com/aloth/olcli) — Overleaf CLI for AI coding agents. Sync, pull, push, and compile LaTeX projects from the command line.
- [OpenWiki](https://github.com/langchain-ai/openwiki) — LangChain's CLI that writes and maintains a linked Markdown wiki of your codebase for coding agents. Tracks each fact back to source evidence so updates only touch what changed, and links wikis across related repos for search over MCP. Integrates with Codex, Claude Code, OpenCode, Cursor, GitHub Copilot CLI, Kiro, and Pi. MIT.
- [Pinky](https://github.com/DIYgod/pinky) — Desktop app and MCP server that lets coding agents operate real iPhones and Android phones while you watch, approve risky steps, and take over. Apache-2.0, pre-alpha.
- [PlaceCall](https://github.com/voygr-tech/placecall) — Agent skill and MCP server that phones US businesses and returns the outcome and transcript.
- [ponytail](https://github.com/DietrichGebert/ponytail) — Agent skill that pushes coding agents toward the smallest working solution instead of over-building. Installs as a plugin or rules file across 20 agents (Claude Code, Cursor, Codex, and more). Benchmarked against a no-skill baseline on real agentic sessions: ~54% less code and ~22% fewer tokens with every safety guard intact. MIT.
- [PowerSkills](https://github.com/aloth/PowerSkills) — PowerShell automation toolkit for AI agents. Structured JSON control over Windows — Outlook, Edge browser, desktop, and system operations.
- [QuantDinger](https://github.com/OpenByteInc/QuantDinger) — MCP server and CLI for comparing Python strategy backtests and inspecting the settings behind each run on a self-hosted instance.
- [re_gent](https://github.com/regent-vcs/re_gent) — Version control purpose-built for AI coding agent activity. Auto-captures every agent turn (Claude Code, Codex, OpenCode) as an inspectable step, with `rgt log`, `rgt blame`, and `rgt show` for auditable, prompt-level history alongside your existing git workflow.
- [sandbaseai/sandbase-harness](https://github.com/sandbaseai/sandbase-harness) — Self-hosted agent runtime with MCP tools, sandboxed execution, sessions, approvals, audit trails, and replay.
- [Screenpipe](https://github.com/screenpipe/screenpipe) — Local computer history that gives AI agents searchable screen and audio context.
- [Sculta](https://github.com/wrong-nebula/sculta) — Pure-Rust headless 3D polyhedral modeling engine for AI agents with a declarative pipe language, CLI, WASM build, and MCP server. GPL-3.0.
- [SerpApi MCP Server](https://github.com/serpapi/serpapi-mcp) — Official MCP server that gives AI agents live Google, Bing, YouTube, Amazon and other search results, plus individual web page extraction.
- [Superpowers](https://github.com/obra/superpowers) — Agentic skills framework and software development methodology for coding agents. Enforces design-before-code, tests-before-features workflows. Works with Claude Code, Codex, Gemini CLI, OpenCode, Cursor, and GitHub Copilot.
- [TabRetake](https://github.com/gnawbit/tabretake) — Record repeatable demo GIFs and vertical videos from JSON steps, with retake repair for AI agents.
- [Tapetide MCP](https://github.com/Tapetide-hq/nse-bse-indian-stock-market-data-mcp) — MCP server giving agents Indian stock market data for about 8,200 NSE and BSE stocks.
- [Tenderline.uk](https://tenderline.uk/ai-assistant) — Hosted read-only Streamable HTTP MCP server (`https://mcp.tenderline.uk/mcp`, OAuth 2.1) and 4 MIT skills ([vividanalyticsuk/tenderline-ai-integrations](https://github.com/vividanalyticsuk/tenderline-ai-integrations)) for UK public procurement intelligence: Find a Tender and Contracts Finder search, buyer and supplier profiles, CPV lookup, and lot-level competition.
- [ViralForge](https://github.com/fendouai/ViralForge) — Open-source CLI and MCP tools for local short-video structure analysis, editable VFML projects, and costed variant scripts.
- [Xquik](https://github.com/Xquik-dev/x-twitter-scraper) — Agent skill and MCP server for X data workflows.

### Memory & State
- [agentmemory](https://github.com/rohitg00/agentmemory) — Persistent cross-session memory for coding agents (Claude Code, Codex, Copilot CLI, Cursor, Gemini CLI, OpenCode, pi, Hermes, OpenClaw, or any MCP client). Hybrid BM25 + vector + graph retrieval over local SQLite with no external database; keyless mode or free on-device embeddings; reproducible LongMemEval-S harness. Apache-2.0.
- [Busabase](https://github.com/busabase/busabase) — Open-source database and workspace for agents with persistent context and permission-aware, auditable ChangeRequests.
- [claude-mem](https://github.com/thedotmack/claude-mem) — Cross-session persistent memory for AI coding agents. Captures session activity, compresses it with AI, and injects relevant context into future sessions. Works with Claude Code, OpenClaw, Codex, Gemini, Hermes, Copilot, and more. Apache-2.0.
- [ClickHouse Loom](https://github.com/ClickHouse/loom) — Self-hosted MCP server giving agents shared long-term memory, document search and a code index, stored in ClickHouse. Apache-2.0.
- [deja-vu](https://github.com/vshulcz/deja-vu) — Local cross-session memory, BM25F search, uncommitted file recovery, and handoff CLI and MCP server across 43 coding agents over SQLite. MIT.
- [funes](https://github.com/huggingface/funes) — Durable, searchable memory of past agent sessions. Indexes Claude Code, Codex, pi, and Hermes; recall over MCP; publish as a Hugging Face dataset. Apache-2.0.
- [Headroom](https://github.com/headroomlabs-ai/headroom) — Context compression layer for AI agents. Reduces tool outputs, logs, RAG chunks, and files by 60–95% before they reach the LLM—without loss of answer quality. Library, proxy, and MCP server modes; reversible compression; supports Claude Code, Codex, Cursor, and Aider.
- [Hindsight](https://github.com/hindsightai/hindsight) — Agent memory that learns: state-of-the-art memory layer for AI agents with persistent, personalized recall.
- [LeanCTX](https://github.com/yvgude/lean-ctx) — Single-binary Rust context layer between AI coding agents and their environment. Compresses file reads and shell output, caches results, keeps persistent session memory, enforces path-jail security, and tracks token budgets. MCP-native with 30+ agent compatibility. Apache-2.0.
- [Letta](https://github.com/letta-ai/letta) — Stateful agents with long-term memory (formerly MemGPT).
- [Lobu](https://github.com/lobu-ai/lobu) — Shared company context, identities, approvals and governed actions for AI agents.
- [Mem0](https://github.com/mem0ai/mem0) — Universal memory layer for AI agents. Persistent, contextual.
- [Memori](https://github.com/MemoriLabs/Memori) — Agent-native memory infrastructure. LLM-agnostic layer that turns agent execution and conversation into structured, persistent state for production systems.
- [MemPalace](https://github.com/MemPalace/mempalace) — Local-first agent memory that stores conversation history verbatim (no summarizing or extraction) and retrieves it with scoped semantic search over a wings/rooms/drawers index. Pluggable backends (ChromaDB default; SQLite, Rust, Milvus, Qdrant, pgvector), MCP server, and mining of Claude Code sessions; reports 96.6% R@5 on LongMemEval with zero API calls. MIT.
- [Mirabase](https://github.com/mirabase/mirabase) — Open-source context system where agents share versioned files, searchable knowledge, and cited long-term memory over MCP, with one token-budgeted context pack per task.
- [OpenViking](https://github.com/volcengine/OpenViking) — Self-evolving context database for AI agents unifying agent memory, knowledge RAG, and skills; includes a portable Agent Plugins package format (agent-plugins.org). AGPL-3.0.
- [ReMe](https://github.com/agentscope-ai/ReMe) — Alibaba's memory management kit for agents (formerly MemoryScope). File-based and vector-based memory with a dynamic procedural memory framework.
- [SoL-Pi](https://github.com/NVlabs/SoL-Pi) — NVIDIA Research's token-efficiency extension for the pi coding agent, discovered through scaled auto-research loops ([paper](https://arxiv.org/abs/2609.20519)). Four opt-in mechanisms: edit-plus-validation fused into one tool call, paged handles for large repeated observations, compact log receipts whose every quotation is verified against the archived source, and plan-aware context compaction. No pi patches required. MIT.
- [tigerless-labs/agent-memory](https://github.com/tigerless-labs/agent-memory) — Long-term memory runtime for any agent where plain Markdown files are the source of truth and the SQLite FTS5 index is a rebuildable cache. Recall returns ranked file paths instead of pasted text, writes fire automatically at conversation boundaries, and a sleep-time pass consolidates memories but only ever proposes deletions. One store shared across Claude Code, Codex CLI, Hermes, and any shell-capable agent; no API keys. MIT, v0.1.0 (install from source).
- [token-optimizer](https://github.com/alexgreensh/token-optimizer) — Token and context optimizer for coding agents: cuts wasted tokens and survives compaction.
- [TokenEconomizer](https://github.com/microsoft/TokenEconomizer) — Microsoft Research and UC Berkeley's black-box cost control for coding agents. Learns repository "micro-skills" from past sessions, prunes unused tools, and interrupts failure loops; reports 18–31% lower cost on SWE-Bench without changing the agent. Apache-2.0.
- [Zep](https://github.com/getzep/zep) — Long-term memory for AI assistants.

### Monitoring & Observability
- [Arize Phoenix](https://github.com/Arize-ai/phoenix) — ML & LLM observability.
- [Bifrost](https://github.com/maximhq/bifrost) — Open-source, OpenAI-compatible AI gateway with multi-provider routing, fallbacks, MCP, and observability.
- [Future AGI](https://github.com/future-agi/future-agi) — Open-source, end-to-end, self-hostable platform for evaluating, observing, and improving LLM and AI agent apps. Tracing, evals, simulations, datasets, gateway, and guardrails in one stack.
- [Helicone](https://www.helicone.ai/) — LLM observability and cost tracking.
- [Kaeso](https://github.com/logicplanes/kaeso) — Self-hosted AI gateway with request logs that record cost and timing.
- [Langfuse](https://github.com/langfuse/langfuse) — Open-source LLM observability. Traces, evals, prompt management.
- [LangSmith](https://smith.langchain.com/) — LangChain's debugging and monitoring platform.
- [LangWatch](https://github.com/langwatch/langwatch) — Open-source platform to trace, evaluate and test LLM apps and agents, with agent simulations and prompt management.
- [OrcaReplay](https://github.com/Continuum-AI-Corp/OrcaReplay) — Records a coding-agent run below the harness and replays it offline byte-for-byte, or forks it from a checkpoint onto another model.
- [traceroot](https://github.com/traceroot-ai/traceroot) — Open-source platform that traces agent runs, checks production traces with LLM-judge detectors, and groups repeated failures into signals.

### Data Extraction
- [Crawl4AI](https://github.com/unclecode/crawl4ai) — Open-source LLM-friendly web crawler. High-performance async crawling.
- [Firecrawl](https://github.com/firecrawl/firecrawl) — Turn entire websites into LLM-ready markdown or structured data.

### Vector Databases
- [Azure AI Search](https://azure.microsoft.com/products/ai-services/ai-search) — Enterprise search with vector + hybrid capabilities.
- [ChromaDB](https://github.com/chroma-core/chroma) — Lightweight embedding database.
- [Pinecone](https://www.pinecone.io/) — Managed vector database.
- [Qdrant](https://github.com/qdrant/qdrant) — High-performance vector search.
- [Weaviate](https://github.com/weaviate/weaviate) — Open-source vector database.

### Sandboxing & Execution
- [AgentBox](https://github.com/madarco/agentbox) — Run multiple coding agents (Claude Code, Codex, OpenCode) in parallel, each in its own sandboxed VM across local Docker, self-hosted, or cloud (Hetzner, Daytona, Vercel, E2B). Sub-1s checkpoints, per-box browser/VS Code/shells. MIT.
- [AgentENV](https://github.com/kvcache-ai/AgentENV) — Distributed platform for running agent environments at scale. Standardized, reproducible sandboxed environments for agent execution, evaluation, and RL training workloads. MIT.
- [Ailoy](https://github.com/brekkylab/ailoy) — Open-source agent SDK that runs each agent in its own microVM sandbox, for Python, Node.js and Rust. Apache-2.0.
- [Cloudroom](https://github.com/davidondrej/cloudroom) — Open-source runtime that runs Claude Code, Codex, Pi, and OpenCode in isolated cloud sandboxes and teleports live sessions between macOS and the cloud. Apache-2.0.
- [CubeSandbox](https://github.com/TencentCloud/CubeSandbox) — Tencent Cloud's instant, concurrent, secure, and lightweight Rust-based sandbox for AI agents. Sub-second cold start with strong isolation for tool execution and code interpreters.
- [Daytona](https://www.daytona.io/) — Secure and elastic infrastructure for running AI-generated code.
- [devvm](https://github.com/devvmhq/devvm) — Isolated per-project Linux VM sandboxes on macOS and Linux (via Lima/QEMU) preloaded with your project's toolchain for humans or coding agents. MIT.
- [E2B](https://github.com/e2b-dev/e2b) — Cloud sandboxes for AI agents. Secure code execution environments.
- [forkd](https://github.com/deeplethe/sandstorm) — `fork()` for AI agent microVMs. Spawn 100 children in ~100ms from a warm parent, BRANCH a live VM in ~150ms. KVM-isolated with snapshot copy-on-write. Apache-2.0.
- [GitHub Agentic Workflows](https://github.blog/changelog/2026-02-13-github-agentic-workflows-are-now-in-technical-preview/) — AI agents running within GitHub Actions. Markdown-based workflow definitions.
- [Mirage](https://github.com/strukto-ai/mirage) — Unified virtual filesystem for AI agents. Gives agents a consistent, sandboxed view across local, cloud, and ephemeral storage. Apache-2.0.
- [Moltworker](https://github.com/cloudflare/moltworker) — Cloudflare's open-source framework for deploying personal AI agents on Workers with sandboxed execution.
- [NemoClaw](https://github.com/NVIDIA/NemoClaw) — NVIDIA's open-source reference stack for running always-on agents (OpenClaw, Hermes) more securely inside NVIDIA OpenShell sandboxes. Provides guided onboarding, hardened blueprints, routed inference, network policy, and lifecycle management via a single CLI. Announced at GTC Taipei (June 2026).
- [Sandbox Runtime](https://github.com/anthropics/sandbox-runtime) — Anthropic's lightweight, container-free OS-level sandboxing tool enforcing filesystem and network restrictions on arbitrary processes. Built for Claude Code, released as an open-source research preview to help the ecosystem build safer agentic systems.
- [SmolVM](https://github.com/CelestoAI/celesto) — Open-source microVM sandbox infrastructure for code execution, browser use, and AI agents. macOS/Linux support, snapshotting, pause/resume, and persistent environments across turns. Apache-2.0.
- [SPACE](https://github.com/perplexityai/SPACE) — Perplexity's self-hosted Sandboxed Platform for Agentic Code Execution. Runs agent and user code in isolated Firecracker microVMs behind an HTTP/SSE API, with templates, pause/suspend/wake, Kubernetes warm pools, snapshot restore, and an E2B compatibility wrapper so the E2B Python SDK works against it. Deploys locally on Kind or via a reference EKS setup. Rust, Apache-2.0, pre-1.0.
- [TestMu Embody](https://github.com/LambdaTest/embody) — Hosted MCP server that leases Macs, Linux VMs, simulators, emulators, and real phones to AI agents.

## Evaluation & Testing

- [agent-qa](https://github.com/vostride/agent-qa) — Self-improving QA agent for natural-language web/mobile regression tests with memory, MCP, and skills.
- [AgentBench](https://github.com/THUDM/AgentBench) — Tsinghua's multi-dimensional agent benchmark.
- [AgentBoard](https://github.com/hkust-nlp/AgentBoard) — Multi-round agent evaluation platform.
- [agentest](https://github.com/srpadmanabhuni/agentest) — pytest plugin for AI agents that checks recorded traces and tool calls offline with fixed rules, with no LLM judge.
- [ClawBench](https://github.com/TIGER-AI-Lab/ClawBench) — Live-site benchmark for browser agents completing everyday online workflows.
- [ExploitGym](https://github.com/sunblaze-ucb/exploitgym) — Large-scale benchmark built from real-world CVEs for evaluating whether AI agents can develop working exploits. From UC Berkeley's Sunblaze lab. Apache-2.0.
- [GAIA](https://huggingface.co/gaia-benchmark) — General AI Assistants benchmark by Meta.
- [LangTest](https://github.com/PacificAI/langtest) — Testing framework for delivering safe & effective language models.
- [mobile-agent-testers](https://github.com/pierridotite/mobile-agent-testers) — Parallel exploratory mobile QA running Claude Code agents across iOS Simulators and Android emulators on GitHub Actions to catch broken flows, layout, and accessibility bugs. MIT.
- [RuLES](https://github.com/normster/llm_rules) — Benchmark for evaluating rule-following in language models.
- [SWE-bench](https://www.swebench.com/) — Benchmark for software engineering agents.
- [ToolBench](https://github.com/OpenBMB/ToolBench) — Benchmark for tool-use capabilities.
- [ToolEmu](https://github.com/ryoungj/ToolEmu) — LM-based emulation framework for identifying risks of agents with tool use (ICLR '24).
- [UQLM](https://github.com/cvs-health/uqlm) — Uncertainty quantification for LLMs. UQ-based hallucination detection.
- [WebsiteBench](https://github.com/TIGER-AI-Lab/WebsiteBench) — TIGER-AI-Lab benchmark testing whether AI agents can reverse-engineer and rebuild 70 full-stack websites through browser exploration. Apache-2.0.

## Safety & Governance

- [Agent Governance Toolkit](https://github.com/microsoft/agent-governance-toolkit) — Microsoft's runtime governance infrastructure for AI agents. Deterministic policy enforcement, zero-trust identity, execution sandboxing, and SRE. Covers all 10 OWASP Agentic Top 10 risks across Python, TypeScript, .NET, Rust, and Go.
- [Agentic Security](https://github.com/msoedov/agentic_security) — LLM vulnerability scanner and AI red teaming kit.
- [Anthropic Constitutional AI](https://www.anthropic.com/index/constitutional-ai-harmlessness-from-ai-feedback) — Self-improving AI safety through constitutions.
- [Azure AI Content Safety](https://azure.microsoft.com/products/ai-services/ai-content-safety) — Content moderation for AI outputs.
- [Deepsec](https://github.com/vercel-labs/deepsec) — Vercel Labs' security harness for finding vulnerabilities in your codebase powered by coding agents. Apache-2.0.
- [DevLab MCP Scanner](https://github.com/devlab-group/mcp-scanner) — Security scanner for MCP servers that traces tool inputs to command, file and network sinks in source and npm/PyPI packages, and checks live-server authentication. Apache-2.0.
- [Gram](https://github.com/speakeasy-api/gram) — MCP control plane with role-scoped access, policies, threat detection, and searchable audit events.
- [Guardrails AI](https://github.com/guardrails-ai/guardrails) — Validation framework for LLM outputs.
- [IronCurtain](https://github.com/provos/ironcurtain) — Open-source security layer for autonomous AI agents. Runs agents in isolated VMs to prevent prompt injection and rogue behavior.
- [LangFair](https://github.com/cvs-health/langfair) — Python library for LLM bias and fairness assessments.
- [NeMo Guardrails](https://github.com/NVIDIA-NeMo/Guardrails) — NVIDIA's programmable guardrails.
- [Numbat](https://github.com/perplexityai/numbat) — Perplexity's endpoint visibility tool for AI agent activity. On-device detection, optional pre-action blocking, and forensic reconstruction of what an agent did. Apache-2.0.
- [open-kritt](https://github.com/Kritt-ai/open-kritt) — Self-hosted vulnerability research platform that orchestrates AI agents to find and validate security issues in code. Reusable workflow playbooks, parallel focused scans via Codex or Claude Code, de-duplicated and severity-ranked findings, and PoC/report export. Bring your own model access (OpenAI, Anthropic, OpenRouter, xAI). AGPL-3.0.
- [PromptInject](https://github.com/agencyenterprise/PromptInject) — Framework for quantitative analysis of LLM robustness to prompt attacks (NeurIPS '22 Best Paper).
- [repo-forensics](https://github.com/alexgreensh/repo-forensics) — Offline security scanner for AI-agent repos, skills, plugins, and MCP servers.
- [Safe RLHF](https://github.com/PKU-Alignment/safe-rlhf) — Constrained value alignment via safe reinforcement learning from human feedback.
- [safeagents](https://github.com/huggingface/safeagents) — Hugging Face's local proxy between coding agents and model APIs that inspects every tool call before execution and blocks risky actions. Apache-2.0.
- [SkillSpector](https://github.com/NVIDIA/SkillSpector) — NVIDIA's security scanner for agent skills: answers whether a skill is safe to install before you install it. 71 vulnerability patterns across 17 categories (prompt injection, data exfiltration, supply chain, MCP tool poisoning), static plus optional LLM semantic analysis, live OSV.dev CVE lookups, and terminal/JSON/Markdown/SARIF reports. Part of the NVIDIA Verified Skills pipeline. Apache-2.0.

## Research Papers

### Surveys & Overviews
- [The Rise and Potential of Large Language Model Based Agents](https://arxiv.org/abs/2309.07864) (2023) — Comprehensive survey of LLM-based agents.
- [A Survey on Large Language Model based Autonomous Agents](https://arxiv.org/abs/2308.11432) (2023) — Systematic review of agent architectures.
- [Agent AI: Surveying the Horizons of Multimodal Interaction](https://arxiv.org/abs/2401.03568) (2024) — Microsoft Research survey on agent AI.

### Agent Architectures
- [ReAct: Synergizing Reasoning and Acting](https://arxiv.org/abs/2210.03629) (2023) — The foundational Reason + Act paradigm.
- [Toolformer](https://arxiv.org/abs/2302.04761) (2023) — Teaching LLMs to use tools autonomously.
- [Voyager](https://arxiv.org/abs/2305.16291) (2023) — Lifelong learning agent in Minecraft.
- [Generative Agents](https://arxiv.org/abs/2304.03442) (2023) — Stanford's believable simulacra of human behavior.
- [Tree of Thoughts](https://arxiv.org/abs/2305.10601) (2023) — Deliberate problem solving through exploration of reasoning paths.
- [Self-Refine](https://arxiv.org/abs/2303.17651) (2023) — Iterative self-refinement with self-feedback.

### Multi-Agent Systems
- [CAMEL](https://arxiv.org/abs/2303.17760) (2023) — Communicative agents for role-playing.
- [MetaGPT](https://arxiv.org/abs/2308.00352) (2023) — Multi-agent collaboration mimicking software companies.
- [ChatDev](https://arxiv.org/abs/2307.07924) (2023) — Agents collaborating in a virtual software company.
- [NeuroMAS](https://arxiv.org/abs/2605.16757) (2026) — Trainable network of role-free LLM agents whose LoRA adapters are trained jointly with REINFORCE from one shared terminal reward.
- [PaperOrchestra](https://arxiv.org/abs/2604.05018) (2026) — Google's multi-agent framework for automated AI research paper writing, converting unstructured pre-writing materials into submission-ready papers.

### Safety & Evaluation
- [AgentBench](https://arxiv.org/abs/2308.03688) (2023) — Evaluating LLMs as agents across 8 environments.
- [AgentLeak](https://arxiv.org/abs/2602.11510v3) — IEEE Access (2026) benchmark paper evaluating privacy leakage through final outputs and internal coordination channels in multi-agent LLM systems.
- [InjectAgent](https://arxiv.org/abs/2403.02691) (2024) — Indirect prompt injection attacks on tool-integrated agents.
- [R-Judge](https://arxiv.org/abs/2401.10019) (2024) — Benchmarking safety risk awareness for LLM agents.

### Agent Training
- [Group-in-Group Policy Optimization for LLM Agent Training](https://github.com/langfengQ/verl-agent) (2025) — RL-based training for LLM/VLM agents.

## Tutorials & Courses

- [agent-rules-books](https://github.com/ciembor/agent-rules-books) — AGENTS.md rules and skills for AI coding agents (Codex, Cursor, Claude Code) inspired by Clean Code, Refactoring, DDD, Clean Architecture, and DDIA.
- [DeepLearning.AI: A2A Protocol](https://www.deeplearning.ai/short-courses/a2a-the-agent2agent-protocol/) — Short course on Google's Agent2Agent protocol.
- [DeepLearning.AI: Building Agentic RAG](https://www.deeplearning.ai/) — Andrew Ng's course on agentic RAG patterns.
- [Hugging Face: Building AI Agents](https://huggingface.co/learn/agents-course/) — Open course on agent development.
- [LangChain Academy](https://academy.langchain.com/) — Free courses on agents and RAG.
- [Microsoft: AI Agents for Beginners](https://github.com/microsoft/ai-agents-for-beginners) — 12 lessons to get started building AI agents.
- [Microsoft: AI Engineering Coach](https://github.com/microsoft/AI-Engineering-Coach) — Microsoft's open-source curriculum and tooling for "better agentic engineering" — patterns, practices, and exercises for building production-quality AI agents.
- [Microsoft: Build AI Agents with Azure AI Foundry](https://learn.microsoft.com/training/) — Official Microsoft Learn path.
- [Microsoft: MCP for Beginners](https://github.com/microsoft/mcp-for-beginners) — Curriculum for Model Context Protocol with cross-language examples.
- [NeoMundi: Checking booking replies with n8n](https://github.com/neomundi-io/neomundi-use-cases/blob/main/evidence/n8n-neomundi-reservations/README.md) — Compare a booking agent’s replies with the reservation ledger and inspect false alerts using ten synthetic cases.
- [Prompt Engineering Guide](https://github.com/dair-ai/Prompt-Engineering-Guide) — Comprehensive guides for prompt engineering, RAG, and AI agents.

## Use Cases & Case Studies

### Enterprise
- IT Helpdesk Agents — Automated ticket resolution, password resets
- Customer Service — Multi-turn conversation with CRM integration
- Document Intelligence — Contract analysis, compliance checking
- Data Analysis — Natural language to SQL, automated reporting

### Research & Humanitarian
- Disinformation Detection — Agents monitoring information ecosystems
- Disaster Response — Coordinating information flows in crisis situations
- Knowledge Management — Intelligent document retrieval for NGOs

## Community

- [r/AI_Agents](https://www.reddit.com/r/AI_Agents/) — Reddit community
- [AI Agents Discord](https://discord.gg/ai-agents) — Active Discord server
- [awesome-ai-agent-papers](https://github.com/VoltAgent/awesome-ai-agent-papers) — Curated collection of AI agent research papers released in 2026, covering engineering, memory, evaluation, workflows, and autonomous systems.
- [#AIAgents on X](https://x.com/search?q=%23AIAgents) — Twitter/X hashtag

---

## License

[![CC0](https://licensebuttons.net/p/zero/1.0/88x31.png)](https://creativecommons.org/publicdomain/zero/1.0/)

Project name and brand assets: [All Rights Reserved](docs/assets/LICENSE.md).

---

> *Disclaimer: This list aims to be vendor-neutral and community-driven. Inclusion does not imply endorsement by any employer or organization.*
