# Ch. 11 · Understanding deep agents

What separates an agent that books a flight from one that can refactor a codebase over several hours. The chapter is short and conceptual: it places coding agents among other kinds of agents, explains why the classic ReAct loop is *shallow*, and breaks a *deep* agent into four building blocks.

**Main topics**

- Where coding agents fit among agents.
- Why a plain ReAct agent is shallow for long tasks.
- Why the innovation is happening in the harness, not only in the model.
- The four pillars of a deep agent: **planning, subagents, a filesystem and a strong system prompt**.

## A taxonomy of agents

```mermaid
flowchart TB
    subgraph AG["Agents"]
        APP["Agentic applications<br/>fixed flow, the LLM<br/>picks the next step"]
        subgraph RE["ReAct agents · reason → act → observe"]
            SH["Shallow agents<br/>a few iterations<br/>(e.g. book a flight)"]
            subgraph DA["Deep agents · long-horizon tasks"]
                DR["Deep research<br/>Perplexity, ChatGPT, Claude"]
                CA["Coding agents<br/>Claude Code, Devin,<br/>Cursor, Gemini CLI"]
            end
        end
    end
```

- **Agentic applications** follow a fixed flow, and the LLM only chooses the next step (e.g. in a RAG pipeline, whether to retrieve or rewrite the query first).
- **ReAct agents** ([Yao et al., 2022](https://arxiv.org/abs/2210.03629)) run a loop: the LLM calls a tool, the result comes back as an **observation**, and the LLM decides whether to answer or keep going. Almost every modern agent descends from this loop.
- **Coding agents are a subset of deep agents** specialized in software: they write code, run tests, start the app and check the result, like an engineer would.

## Why ReAct is shallow

```mermaid
flowchart LR
    U["Request"] --> L["LLM decides"]
    L -->|tool call| T["Tool runs"]
    T -->|"observation is<br/>appended"| C[("Context grows<br/>every turn")]
    C --> L
    L -->|"enough info"| R["Answer"]
```

Every turn of the loop appends the decision, the tool call and its result to the context. After a few turns that is fine. After dozens, the context bloats and **context rot** sets in: confusion, contradiction and pollution, the failure modes from [Ch. 1](01-context-engineering.md). Quality drops, the agent can go off the rails, and cost and latency rise with every call.

The author's caveat: for short tasks a shallow agent is still the right choice, and many production agents are exactly that.

## Deep agents

Deep agents handle **long-horizon tasks**: complex work with many iterations that can run for minutes, hours or days, and can **pause, ask the user for input and resume**. Deep research tools and coding agents are the main examples. Coding agents, used daily by millions of developers, are the strongest evidence that the approach works.

### The innovation is in the harness

LLMs improve **incrementally**. What moves fast is the layer built around them, the **agent harness**: a ready-made environment on top of a framework and a runtime, with default prompts, tool handling, planning and file access already in place. Hence the term *harness engineering*: the edge comes not only from the model but from how it is harnessed.

## What makes an agent deep?

There is **no formal definition**. An agent is deep if it completes **long, complex tasks with quality and reliability**, which means keeping its context under control. The core problem is, again, **context engineering**. Most deep agents solve it with four pieces (after LangChain's [Deep Agents](https://blog.langchain.com/deep-agents/) post):

```mermaid
flowchart TB
    DA(("Deep agent"))
    DA --- P["1 · Planning tool<br/>explicit to-do list"]
    DA --- S["2 · Subagents<br/>isolated context"]
    DA --- F["3 · Filesystem<br/>state on disk"]
    DA --- SP["4 · System prompt<br/>identity and limits"]
```

1. **Planning tool.** An explicit to-do list, not the model's hidden reasoning. Items move from pending to in progress to done, and when a step fails the agent **replans** instead of retrying blindly. The plan keeps the goal in view after many turns.
2. **Subagents.** The main agent delegates to specialized copies of itself, each with its own prompt, tools and **context window**. Only the final result comes back, so the main context stays clean, and subagents can run in parallel. The book compares it to hiring a professional: you describe the job clearly and only care about the outcome.
3. **Filesystem.** Tools to read, write, edit and search files (`Read`, `Write`, `Edit`, `Glob`, `Grep` in Claude Code). The agent **writes** intermediate results to disk instead of carrying them in context, and **selects** only what the next step needs. The goal is the smallest context that still covers everything needed.
4. **System prompt.** Long, carefully curated prompts that set identity, scope and limits. A good one gives a **reasoning framework and heuristics, not a rigid flowchart**: the Goldilocks zone from Ch. 1.

## Summary

- A **shallow** (ReAct) agent works for a few steps but bloats its own context on long tasks.
- A **deep** agent keeps quality over long tasks through **planning, subagents, a filesystem and a strong system prompt**.
- These pillars are context engineering built into the harness, and coding agents like Claude Code are deep agents.
- Deep is not always better: for short tasks, a simple ReAct agent is cheaper and simpler.
