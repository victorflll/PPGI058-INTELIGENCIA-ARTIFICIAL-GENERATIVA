# Vibe coding vs. spec-driven design

The seminar demonstration repeats the chapter 2 experiment. **HookHub**, a Next.js + Tailwind web app for browsing open-source Claude Code hooks, is built twice with Claude Code:

- **Run A, vibe coding:** a single prompt describing the app, with no questions, no spec and no plan.
- **Run B, spec-driven design:** research first, answer Claude's clarifying questions, write a spec with acceptance criteria, plan the implementation against those criteria, and only then write code.

Both runs used the **same model** (Claude Opus 5.5, Claude Code v2.1.332), the **same stack** (Next.js 16, React 19, Tailwind v4) and took place on the **same day**. Only the workflow changed. Spec-driven design came out clearly ahead. The rest of this page shows how.

```mermaid
flowchart TB
    subgraph A["Run A · vibe coding"]
        A1["One prompt"] --> A2["Code"] --> A3["lint + build"]
    end
    subgraph B["Run B · spec-driven design"]
        B1["Plan mode:<br/>research + verify"] --> B2["Clarifying<br/>questions"] --> B3["Spec<br/>AC1–AC10"]
        B3 --> B4["Human edits<br/>the spec (§7)"] --> B5["Plan mapped<br/>to the ACs"] --> B6["Implement"] --> B7["lint · typecheck ·<br/>unit · build · E2E"]
    end
```

## Run A: vibe coding

The whole run was one prompt. Its fields (name, category, description, GitHub link) are the same ones the book's spec prompt uses:

```text
build an app called hookHub on web using next.js and tailwind, it's a page that displays a grid
of open-source claude code hooks with their name, category, description and gitHub link
```

Claude went straight to work. It scaffolded the app, ran a few quick GitHub lookups for repo descriptions, wrote `src/data/hooks.ts`, a `HookCard` and a `HookGrid` with search and category filters, then ran lint and build. It took about **3 minutes**, and Claude asked no questions.

The result looks good at first glance:

![Run A: the vibe-coded HookHub home page](figures/vibe-home.png)

*Run A home page: a hero section, a search box, category chips and a grid of 16 cards. Repo names are cut off mid-name ("disler/claude-code-hooks-…").*

![Run A at 360px wide](figures/vibe-mobile.png)

*Run A on a 360px phone screen.*

Look more closely, though, and the problems show:

- **What counts as a "hook" was never settled.** Six of the 16 cards are toolkits, SDKs or hook managers (`cchooks`, a PHP SDK, `claudekit`…), not hooks you can install. The categories ("Toolkits", "SDK & Frameworks") were invented to fit them.
- **The data is unverified.** In its own summary, Claude warned that four descriptions were *"written from what I know of the project and they could be off"*, and that *"the hook events on each card are also my own summary, not checked against each project, so treat them as approximate."* One card even uses a repo name that now redirects.
- **Cards link to whole repositories**, not to the hook script. "Bash Command Validator" points to the entire `anthropics/claude-code` repo.
- **No definition of done.** It has no detail page, no copyable config, no tests and no accessibility or responsive checks. "Lint and build pass" was the only verification.

The same search run in both apps shows the gap:

![Run A: searching "secret" returns nothing](figures/vibe-search.png)

*Run A: searching **secret** finds **0 of 16 hooks**. A secret-protection hook is one of the most common hooks people write, and the vibe-coded catalog doesn't have one.*

## Run B: spec-driven design

### 1. Research and ask, before writing anything

The session started in **plan mode** (read-only), with a prompt that asks for research, questions and a spec, and explicitly says *don't write code*:

```text
I'm building "hookhub", a Next.js + Tailwind web app to browse open-source Claude Code hooks.
First research how Claude Code hooks work (events, settings.json config) and find real
open-source hook repos on GitHub, then ask me any clarifying questions. After that, plan a short
spec at specs/hookhub-spec.md covering the data model, categories based on real hook events,
MVP features (search, filters, hook detail), at least 10 real hooks with verified GitHub links
as seed data, and acceptance criteria. Don't write code.
```

Claude read the official [hooks reference](https://code.claude.com/docs/en/hooks), searched GitHub, and then **verified** its sources:

- it checked **18 seed URLs**, and all returned HTTP 200;
- it confirmed which events each hook uses by reading the repo's real `hooks.json`, settings file or source;
- when it hit the GitHub API rate limit, it switched to `raw.githubusercontent.com` rather than guessing.

### 2. Clarifying questions

Before writing the spec, Claude asked four questions. The human answered:

| Question | Answer |
|---|---|
| Where does the hook data come from in the MVP? | Static JSON in the repo |
| How should hooks be categorized? (Claude Code has ~30 hook events) | Event group + purpose tags |
| Which extra feature, beyond search, filters and a detail page? | Copy a `settings.json` snippet |
| Which Next.js setup? | App Router + TypeScript |

### 3. The spec

Claude wrote `specs/hookhub-spec.md` with six sections:

1. Overview
2. How Claude Code hooks work (config files, the `hooks → event → matcher → handlers` nesting, exit codes 0 and 2)
3. A typed data model
4. MVP features
5. **15 real seed hooks** from 5 repositories
6. **Acceptance criteria AC1–AC10**

The categories come from the **real hook events**, grouped into *tool, prompt, session, agent, notification* and *context*, instead of being invented:

```ts
interface Hook {
  slug: string;              // unique, URL-safe
  name: string;
  description: string;       // 1–2 sentences
  events: HookEvent[];       // ≥1, e.g. "PreToolUse"
  matcher?: string;          // e.g. "Bash", "Write|Edit"
  handlerType: "command" | "http" | "mcp_tool" | "prompt" | "agent";
  tags: PurposeTag[];        // security, quality, formatting, testing, git…
  effect: "blocks" | "observes";   // added later, see step 5
  language: string;
  repo: { owner: string; name: string; url: string; license?: string };
  sourceUrl: string;         // direct link to the script, not just the repo
  configSnippet: string;     // ready-to-paste settings.json block
  addedAt: string;
}
```

A few of the acceptance criteria, each one concrete and testable:

| ID | Criterion |
|---|---|
| AC1 | `data/hooks.json` has ≥ 10 entries. Every entry type-checks, every slug is unique, every URL starts with `https://github.com/`. |
| AC3 | Searching `secret` shows **Protect Secrets**. Searching `xyz123` shows the empty state. |
| AC5 | Search and filter state lives in the URL, so reloading or sharing it restores the same results. |
| AC7 | **Copy** puts a valid `settings.json` snippet on the clipboard. |
| AC8 | `/hooks/does-not-exist` returns 404. |
| AC9 | `next build` succeeds with every detail page static. Lint and typecheck pass, and there is no horizontal scroll at 360px. |

### 4. The human edits the spec

The spec is a document the team **owns**. Before implementation, a section 7, *Visual design*, was added by hand: light/dark themes with a toggle and no flash on load, a Vercel/Linear-style look, a Blocks/Observes badge on each card, full `owner/repo` names that are never truncated, and a two-column detail page with syntax-highlighted JSON.

### 5. Plan the implementation against the acceptance criteria

```text
Read @specs/hookhub-spec.md and plan the MVP implementation step by step, mapping each step to
the acceptance criteria
```

Claude produced a **9-step plan** with an *AC → step* table. It also noticed that §7 had no acceptance criteria of its own, so it proposed **AC11–AC13** (theme, card badges, two-column detail) to make the human's edit testable. It added an explicit `effect` field for the Blocks/Observes badge, because guessing it from the events would mislabel hooks such as a logger that listens on `PostToolUse` but never blocks anything.

### 6. A checkpoint: plan ≠ permission to build

After the plan was approved, Claude started scaffolding. Claude Code's safety check **blocked** the step that copies files into the project, because the request had been to *plan*, not to *implement*. Claude stopped, left the project untouched and asked for explicit approval. This is the permission system from [chapter 2](../theory/02-the-gist-of-claude-code.md) doing its job: the human stays in control.

### 7. Implement

```text
go ahead and implement the plan
```

Claude implemented the plan step by step, re-reading the Next.js 16 docs bundled in the project before using each API. It built search, filters with URL state, detail pages, the copy button, a 404 page and the theme toggle, then wrote **45 unit tests** (Vitest) and **25 browser tests** (Playwright). The tests caught real problems, and Claude fixed them:

- an amber badge that **failed WCAG contrast** in light mode was darkened;
- a flaky test clicked *Copy* before the page had hydrated, so the test now waits until the button responds;
- Next 16 rejected two APIs the plan had assumed, so Claude switched to their Next 16 equivalents and kept every page static.

Final check: lint, typecheck, unit tests, production build and E2E all pass, covering **AC1–AC13**. Before reporting done, Claude also looked at screenshots in light, dark and mobile.

### The result

![Run B: the spec-driven HookHub home page](figures/spec-home.png)

*Run B home page: a hero with a "What is a hook?" line, search, event-group chips color-coded by group, purpose tags, event and language selects, a result count, and cards with Blocks/Observes badges and full `owner/repo` names.*

![Run B: searching "secret"](figures/spec-search.png)

*Run B: the same search, **secret**, finds **Protect Secrets**. That is AC3, which is in the spec and covered by a test.*

![Run B: filters combined and kept in the URL](figures/spec-filters.png)

*Run B: group **Tool** + tag **#security** narrows the list to 4 hooks (AND across filter types). The state lives in the URL, so the view can be shared (AC4, AC5).*

![Run B: hook detail page](figures/spec-detail.png)

*Run B detail page (`/hooks/block-dangerous-commands`): events, matcher, handler, language, license, repository, a link to the actual source file, and a highlighted `settings.json` snippet with a **Copy** button (AC6, AC7, AC13).*

![Run B: dark theme](figures/spec-dark.png)

*Run B dark theme. It follows the system setting unless the user chose otherwise (AC11).*

![Run B: unknown hook returns 404](figures/spec-not-found.png)

*Run B: `/hooks/does-not-exist` returns a proper 404 page (AC8).*

![Run B at 360px wide](figures/spec-mobile.png)

*Run B on a 360px phone screen, with no horizontal scroll (AC9).*

## Takeaways

- **The spec is written context** (the *write* strategy from [chapter 1](../theory/01-context-engineering.md)). It turns a vague idea into a durable source of truth that both the human and the agent can read, edit and refer to with `@`.
- **Plan mode separates thinking from doing.** Research and verification happen read-only, before any file changes, so mistakes are cheap to fix.
- **Clarifying questions move decisions to the human.** In Run A, Claude silently decided what counts as a hook, how to categorize hooks and what "done" means. In Run B, those were explicit choices.
- **Acceptance criteria are the definition of done.** They told Claude what to test, which is why Run B found and fixed bugs (contrast, hydration, framework APIs) that Run A would have shipped.
- **Vibe coding is fast but unverifiable.** It is fine for a throwaway prototype. For anything that has to be correct, the spec-driven run cost about 10 more minutes and a few human checkpoints, and produced a far better app.
