# Ch. 1 · Context engineering

Why a coding agent is much more than "a prompt plus an LLM", how context grows and goes bad over a long task, the four strategies Claude Code uses to manage it, and how to write a system prompt that is neither too rigid nor too vague.

**Main topics**

- The agent harness, and the move from prompt engineering to context engineering.
- Why context becomes a problem in long, tool-driven tasks.
- Claude Code's four context strategies: **write, select, compress, isolate**.
- System prompts and the *Goldilocks zone*.

## An agent is much more than a prompt

It is common to call tools like Claude Code or Cursor "just wrappers around an LLM". That is partly true, but building a *good* wrapper takes a lot of engineering. The book calls this surrounding layer the **agent harness**:

> The harness is the orchestration layer around the LLM. It is responsible for managing tool calls, controlling the agent loop, handling errors, enforcing guardrails, and, most importantly, deciding what context is sent to the model at each step.

The model call itself is usually simple. What makes an agent reliable is how the system around it manages state, tools, memory and **context**. Context comes from many places:

- the **developer** of the application (the system prompt, the tools);
- the **user** (the request, files they point to);
- **previous interactions**, **tool calls** and other **external data**.

![Types of context entering the LLM context window](figures/fig-1-1-context-window.png)

*Figure 1.1. Instructions, knowledge and tools all compete for space in the same context window. (Adapted by the book from concepts discussed by LangChain.)*

### From prompt engineering to context engineering

| | Prompt engineering | Context engineering |
|---|---|---|
| **Nature** | Static | Dynamic |
| **What you build** | A "perfect" piece of text, and you hope it works | A system that assembles the right context for each step of the task |
| **Scope** | One call | The whole agent loop: memory, retrieval, tool results, sub-agents |

Prompts are static, but context is extremely dynamic. If context is dynamic, building it correctly needs a dynamic system too. Context engineering is the natural evolution of prompt engineering: "garbage in, garbage out" still applies, and LLMs cannot read our minds. Sometimes what the model needs is not data but the right **tools** to fetch the data or act on it.

![The LLM tool calling loop](figures/fig-1-2-tool-calling-loop.png)

*Figure 1.2. The tool calling loop: the LLM asks for a tool call, the tool returns feedback, and the loop repeats until the task is done.*

## Why context becomes a problem

In long, complex tasks every tool call returns results that **pile up** in the context window, turn after turn.

![Context growth across multiple turns](figures/fig-1-3-context-growth.png)

*Figure 1.3. Context growth across turns: each turn carries the system message, the human message and every earlier tool call and feedback.*

If nothing is done, three things happen:

- the context window **exceeds its size limit**;
- **cost and latency** increase;
- the agent's **performance degrades**.

Long contexts fail gradually, as irrelevant or conflicting information accumulates (see Drew Breunig's [How long contexts fail](https://www.dbreunig.com/2025/06/22/how-contexts-fail-and-how-to-fix-them.html)). Three failure modes stand out:

| Failure | What happens |
|---|---|
| **Context poisoning** | A hallucination from a tool call or the LLM enters the context and contaminates the answers that follow. |
| **Context confusion** | Irrelevant information influences the response, even though it has nothing to do with the task. |
| **Context clash** | Different parts of the context contradict each other. |

Some fixes belong to the people who build the agent. Others belong to its **users**: as users of Claude Code we have a lot of influence over what finally reaches the model.

## The four context engineering strategies

Claude Code implements all four strategies from the context engineering literature:

![Write, select, compress and isolate context](figures/fig-1-4-context-strategies.png)

*Figure 1.4. The four categories of context engineering. (Adapted by the book from concepts discussed by LangChain.)*

| Strategy | Idea | How Claude Code does it |
|---|---|---|
| **Write** | Save context outside the window, to reuse later | Persistent memory in `CLAUDE.md` files (project and user) and `@path` imports |
| **Select** | Pull only the relevant context into the window | Dynamic discovery of context files in folders, `/memory` to save rules, tool-specific reminders |
| **Compress** | Keep only the tokens that matter | `/clear` resets the conversation but keeps memory; `/compact` summarizes the history |
| **Isolate** | Split context across separate windows | Subagents with their own context window that return only the result |

Every Claude Code feature covered in the next parts of the seminar fits into one of these four strategies.

### 1. Write: persistent memory

Claude Code has a three-tier memory hierarchy that persists across sessions:

- **Project memory** (`./CLAUDE.md`): shared with the team and version-controlled. It holds the architecture, standards and anything specific to the project.
- **User memory** (`~/.claude/CLAUDE.md`): personal preferences that apply to every project. It is not committed.
- **Imports**: any `CLAUDE.md` can pull in other memory files with `@path`.

```markdown
# Project Context
## Architecture Overview
This is a microservices application using:
- Node.js with Express for API services
- React with TypeScript for frontend
- PostgreSQL with Prisma ORM

## Coding Standards
- Use functional components with hooks
- Write unit tests for all business logic
```

Importing other memory files from any `CLAUDE.md`:

```text
@path/to/memory/file.md
@./relative/path/context.md
@~/global/user/context.md
```

The book also shows a script, hooked to `UserPromptSubmit`, that adds `@./context/...` imports based on the Git branch or the words in the prompt. It checks with `grep -qxF` before appending, so it stays idempotent and `CLAUDE.md` doesn't grow forever.

### 2. Select: intelligent context retrieval

Claude Code looks through folders for useful context files. It also reads parent folders, but prefers the more specific file when there is one. Users can add rules on the fly:

```text
/memory add Always use descriptive variable names
```

Claude asks whether to store the rule at project or user level and updates the right `CLAUDE.md`. Context is also selected **per tool**. Before editing a file, Claude is reminded to check the existing code style and look for existing functions. Before running a command, it is reminded to check for an existing npm script and that the path exists.

### 3. Compress: keep the window small

- **`/clear`** wipes the conversation history but keeps project and user memory. Use it when a conversation has gone in an unhelpful direction.
- **`/compact`** summarizes the conversation, keeping key decisions and dropping minor details. The window gets more room, and cost and latency go down.

### 4. Isolate: subagents

Each **subagent** runs in its own isolated context window and does not inherit the main conversation. The main agent acts as a manager and delegates to specialists, for example a code-review agent (quality and security), a testing agent, or a research agent. Each one has a focused scope and returns only its result. Real subagents are defined in YAML frontmatter files, which later chapters cover.

## System prompts: the Goldilocks zone

"Have a good system prompt" is the most generic advice in AI engineering, but the public collections of agent system prompts (Claude Code, Cursor, Devin…) show how large, structured and carefully iterated they are. Writing one is like giving directions. "Go over there" is useless, and a 50-page manual with every turn is overwhelming. Anthropic calls the sweet spot the **Goldilocks zone**: not too specific, not too vague.

![The Goldilocks zone for system prompts](figures/fig-1-5-goldilocks-zone.png)

*Figure 1.5. Too specific on the left, too vague on the right, just right in the middle. (Source: Anthropic, [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents).)*

| Too specific | Just right | Too vague |
|---|---|---|
| Treats the LLM as a deterministic **state machine** | Clear **identity and scope** | **No actionable guidance** |
| Hard-coded rules: "ask exactly 3 follow-up questions" | A **reasoning framework**, not a flowchart | Assumes shared context: "follow the essence of the brand" |
| Exhaustive enumeration of cases; maintenance becomes a nightmare | **Heuristics**: "choose the simplest solution" | Undefined limits: "escalate if needed" |

If everything is predetermined, you may not need an agent at all: a deterministic workflow would do.

### Example: Claude's Bakery

A **vague** prompt:

```text
You are a bakery assistant. You should attempt to solve customers' issues in a manner
consistent with the principles and essence of the company brand. Escalate to a human
if needed.
```

What are those principles? When is a human "needed"? The model can't know, so different runs behave differently.

A **just right** prompt (abridged):

```text
You are a customer support agent for Claude's Bakery.
You specialize in assisting customers with their orders and basic questions about the
bakery. Use the tools available to you to resolve issues efficiently and professionally.

Response Framework:
1. Identify the core issue
2. Gather necessary context (verify order details, check inventory, review policies)
3. Provide clear resolution (concrete next steps with realistic timelines)
4. Confirm satisfaction

Guidelines:
- When multiple solutions exist, choose the simplest one that fully addresses the issue
- For legal issues, health/allergy emergencies, or financial adjustments beyond standard
  policies, call the human assistance tool
- Acknowledge frustration or urgency and respond with appropriate empathy
```

Why the middle one works:

- **Identity and scope:** customer support for orders and basic questions, not marketing or sales.
- **Empowers instead of constraining:** it sets a goal and trusts the agent to choose the tools.
- **A four-step framework instead of a flowchart:** it works across many scenarios.
- **Clear boundaries and heuristics:** "choose the simplest solution" works like a greedy rule of thumb, and the cases for calling a human are explicit.

The too-specific prompt tries to do the LLM's thinking for it. The vague one gives it nothing to work with. The middle one teaches **principles instead of rules**, which is what modern LLMs are good at applying.

## Summary

- An agent's quality depends on the **context** its harness sends to the model, not just on the prompt.
- Unmanaged context grows with every tool call, which leads to cost, latency, degradation, poisoning, confusion and clash.
- Claude Code applies four strategies: **write** (CLAUDE.md memory), **select** (dynamic retrieval, `/memory`), **compress** (`/clear`, `/compact`) and **isolate** (subagents).
- Good system prompts sit in the **Goldilocks zone**: clear identity and scope, a reasoning framework and heuristics.

Next, [Ch. 2](02-the-gist-of-claude-code.md) puts these ideas to work by building HookHub with Claude Code.
