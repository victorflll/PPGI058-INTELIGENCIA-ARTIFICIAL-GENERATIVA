# Overview

**Before an LLM goes to production, it has to run somewhere.** The first place is your own machine. With LM Studio, a model runs on an ordinary laptop and is already served through an API in the same format used in production, so the application written against it does not change when it moves to a real server.

## The deploy ladder

```mermaid
flowchart LR
  A["💻 Local"] --> B["🔌 API"] --> C["🖥️ Server"] --> D["🚀 Production"]
```

Every deploy starts with a model running somewhere. This section covers the first step and part of the second: running a model locally and exposing it as an API.

## Roadmap

| Step | Topic | Where to look |
|---|---|---|
| 1 | LM Studio, the llama.cpp engine, inference and quantization | [Theory](01-lm-studio-and-the-engine.md) · [Practice 01](../practice/01-running-a-model-locally.md) |
| 2 | What fits on a laptop: VRAM, GPU offload, MoE, and what a local LLM is good for | [Theory](02-what-fits-on-a-laptop.md) · [Practice 01](../practice/01-running-a-model-locally.md) |
| 3 | From chat to API: the local server, the `base_url` switch, and local vs. production | [Theory](03-from-chat-to-api.md) · [Practice 02](../practice/02-the-model-as-an-api.md) |

The **Theory** section follows the presentation slides. The **Practice** section is the live demo, step by step, with every prompt and command needed to reproduce it.

## Presentation slides

The slides were presented in Portuguese.

[Local LLMs with LM Studio: the first step of deploy](pdfs/local-llms-with-lm-studio.pdf)

## Further material

- LM Studio: [lmstudio.ai/docs](https://lmstudio.ai/docs) (app, `lms` CLI, server)
- llama.cpp: [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- GGUF and quantization: [huggingface.co/docs/hub/gguf](https://huggingface.co/docs/hub/gguf)
- Models: [huggingface.co/lmstudio-community](https://huggingface.co/lmstudio-community)
