# What fits on a laptop

Which models an ordinary laptop can run, what happens when a model does not fit in VRAM, how Mixture of Experts models get away with it, and what a local LLM is actually good for.

**Main topics**

- The test machine and the VRAM rule of thumb.
- GPU offload: splitting layers between GPU and CPU.
- Mixture of Experts: large total size, few active parameters.
- Why run locally, and which tasks fit which model.

## The test machine

An ordinary gaming laptop, not a server:

| Component | Spec |
|---|---|
| GPU | RTX 4060 Laptop, 8 GB of VRAM |
| RAM | 32 GB, shared with the system |
| CPU | Intel Core Ultra 7 155H, 22 threads |

**Rule of thumb:** if the model fits entirely in VRAM, it is fast. If it doesn't, LM Studio does **GPU offload**: some layers on the GPU, the rest on the CPU. It works, but it is slower. Always leave ~1 GB of VRAM free for the KV cache and the system.

## Which models run on it

Models downloaded locally, all in 4 bits:

| Model | Size | Fits in 8 GB of VRAM? |
|---|---|---|
| Ministral 3 · 3B | 2.1 GB | yes |
| Nemotron · 4B | 2.8 GB | yes |
| Qwen3.5 · 9B | 5.6 GB | yes |
| Gemma 4 · 12B (multimodal) | 7.0 GB | at the limit (with a large context, part goes to RAM) |
| Gemma 4 · 26B MoE | 16.8 GB | offload GPU + RAM |
| GLM-4.7 · 30B MoE | 18.1 GB | offload GPU + RAM |
| Nemotron · 30B MoE | 24.5 GB | offload GPU + RAM |

![Downloaded models by size against the 8 GB VRAM limit](figures/models-chart.png)

*Model file size against the 8 GB VRAM limit of the test machine. Gemma 4 12B is multimodal: it also understands images.*

## Mixture of Experts (MoE)

How do 26B and 30B models run with 8 GB of VRAM? The model has several "experts", but each token activates only a few:

- **Gemma 4 26B-A4B:** 26 billion in total, ~4 billion active per token.
- **Nemotron 30B-A3B:** 30 billion in total, ~3 billion active.

It needs memory for all the weights, but computes like a small model, so it stays usable even with half of it in RAM. Many large production models are MoE for the same reason: lower cost per token.

## Why run an LLM locally?

| Reason | Why it matters |
|---|---|
| Privacy | Sensitive data (LGPD, health records, contracts) never leaves the machine |
| Offline | Works without internet: field work, lab, airplane |
| Zero cost per token | Once the hardware is paid for, usage has no marginal cost |
| Prototyping | Test the application before paying for cloud GPUs |

## What it is good for

Use cases that are viable on a machine like this one:

| Use | Local model |
|---|---|
| Chat, summarization, translation in Portuguese | Qwen3.5-9B |
| Questions over documents (RAG) | Qwen3.5-9B + nomic-embed |
| Reading images, screenshots and charts | Gemma 4 12B |
| Coding assistant in the editor | Qwen3.5-9B / GLM-4.7-Flash |
| Agents with tool calling and MCP | Qwen3.5-9B / Nemotron |
| Batch classification and data extraction | Ministral 3B / Nemotron 4B |

A small model for simple, repetitive tasks; a larger one for reasoning. That is the same cost decision made in production.

> **In practice:** [practice 01](../practice/01-running-a-model-locally.md) summarizes a document with sensitive data offline with Qwen3.5-9B, then switches to Gemma 4 12B to read this same chart, with VRAM almost full.
