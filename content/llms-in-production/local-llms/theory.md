# Local LLMs with LM Studio

**Before an LLM goes to production, it has to run somewhere.** With LM Studio, that place is your own laptop, and the same model is already served through an API in the same format used in production. Local is the first step of deploying an LLM.

```mermaid
flowchart LR
  A["💻 Local"] --> B["🔌 API"] --> C["🖥️ Server"] --> D["🚀 Production"]
```

This part covers the first step and a piece of the second: what LM Studio is and the engine underneath, which models fit on an ordinary machine, what a local LLM is good for, and how it becomes an API. The rest of the group picks up from the server onwards.

> **Part 1 of 4.** This is the only part of the LLMs in Production group published so far; the other three parts will be added by their authors.

## Presentation slides

The slides were presented in Portuguese.

[Local LLMs with LM Studio: the first step of deploy](pdfs/local-llms-with-lm-studio.pdf)

## What is LM Studio?

A free desktop app (Windows, macOS, Linux) to **download, run and serve** LLMs on your own machine, with no account and no API key.

| Piece | What it does |
|---|---|
| Catalog | Searches and downloads models from Hugging Face |
| Chat | Chatbot interface, with attachments |
| Server | API compatible with OpenAI's |
| ⌨️ `lms` CLI | Everything from the terminal, without opening the UI |

It hides the hard part: compiling a runtime, configuring the GPU, finding the right file. For a deploy-focused topic, the piece that matters most is the **server**.

## The engine underneath

LM Studio is the interface. The model is executed by an **inference runtime**:

| Layer | What it is |
|---|---|
| LM Studio | UI, catalog, server, CLI |
| llama.cpp (Windows/Linux) · MLX (Apple Silicon) | Open-source C/C++ runtime, with CUDA, Vulkan and CPU backends |
| GGUF file | The model weights, already quantized, in a single file |
| Hardware | GPU (VRAM) + CPU (RAM) |

On the test machine, LM Studio installed llama.cpp in three flavors (CPU, CUDA for NVIDIA, and Vulkan) and picks the best one for the hardware. The same llama.cpp ships a `llama-server` used on real servers, which is the bridge to production.

## How inference generates an answer

One token at a time, in a loop:

```mermaid
flowchart LR
  P["📝 Prompt"] --> T["🔢 Tokens"] --> N["🧠 Forward pass"] --> X["🎲 Next token"]
  X -- "↻ appended to the input" --> N
```

- **Prefill:** reads the whole prompt at once (compute-bound).
- **Generation:** every new token reads all the weights from memory (bound by **memory bandwidth**). That is why the GPU helps so much: VRAM has far more bandwidth than RAM.
- **KV cache:** stores the context already processed. A larger context needs more memory.
- **Main metric:** tokens per second (**tok/s**), which LM Studio shows under every answer.

## Quantization: how 9 billion parameters fit on a laptop

Quantization stores each weight with fewer bits. **Size ≈ parameters × bits ÷ 8.** Example with Qwen3.5-9B:

| Format | Bits per weight | Size |
|---|---|---|
| FP16 | 16 | ~18 GB (estimate) |
| Q8_0 | 8 | ~9.5 GB (estimate) |
| Q4_K_M | ~4.8 | 5.6 GB (actual downloaded file) |

It loses a little quality and gains about 3× less memory and more speed; Q4_K_M is the most common sweet spot. `Q4_K_M` means ~4 bits per weight, llama.cpp's "K" method, medium (M) variant. Q8 is more faithful and larger; Q3/Q2 are smaller and worse. Production follows the same logic: quantizing to fit in fewer GPUs means lower cost.

## What fits on this machine

The test machine is an ordinary gaming laptop, not a server:

| Component | Spec |
|---|---|
| GPU | RTX 4060 Laptop, 8 GB of VRAM |
| RAM | 32 GB, shared with the system |
| CPU | Intel Core Ultra 7 155H, 22 threads |

**Rule of thumb:** if the model fits entirely in VRAM, it is fast. If it doesn't, LM Studio does **GPU offload**: some layers on the GPU, the rest on the CPU. It works, but it is slower. Always leave ~1 GB of VRAM free for the KV cache and the system.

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

Gemma 4 12B is multimodal: it also understands images.

![Downloaded models by size against the 8 GB VRAM limit](figures/models-chart.png)

### Mixture of Experts (MoE)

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

Use cases that are viable on a machine like this one:

| Use | Local model |
|---|---|
| Chat, summarization, translation in Portuguese | Qwen3.5-9B |
| Questions over documents (RAG) | Qwen3.5-9B + nomic-embed |
| Reading images, screenshots and charts | Gemma 4 12B |
| ‍Coding assistant in the editor | Qwen3.5-9B / GLM-4.7-Flash |
| Agents with tool calling and MCP | Qwen3.5-9B / Nemotron |
| Batch classification and data extraction | Ministral 3B / Nemotron 4B |

A small model for simple, repetitive tasks; a larger one for reasoning. That is the same cost decision made in production.

## Turning the model into an API

The local server is the first step of the deploy. It listens on `localhost:1234`:

```bash
# start the server and load the model
lms server start
lms load qwen/qwen3.5-9b

# any system calls it over HTTP
curl http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen/qwen3.5-9b",
       "messages": [{"role": "user", "content": "Olá!"}]}'
```

Endpoints follow the OpenAI format: `/v1/chat/completions`, `/v1/embeddings`, `/v1/models`.

### Why OpenAI compatibility matters for deploy

The application code doesn't change, only the address:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:1234/v1",  # development: the laptop
    api_key="lm-studio",
)
# production: base_url of the inference server (vLLM, llama.cpp...)
```

**Changing the `base_url` is switching from local to production.** Develop locally, ship to production without rewriting.

## Towards production

| | Local | Production |
|---|---|---|
| Users | 1 | many at the same time |
| Focus | latency | throughput (batching, queues) |
| Availability | machine turned on | 24/7, with replicas |
| Security | localhost | authentication, rate limits, logs |
| Tools | LM Studio | vLLM, TGI, llama.cpp server, Kubernetes |

### Limitations of local use

- **Memory:** 8 GB of VRAM limits the size of the model and of the context.
- **Quality:** smaller models make more mistakes and hallucinate more on hard tasks than cloud models.
- **Scale:** a laptop can't serve several simultaneous users with good latency.

For study, prototyping and sensitive data, local use works well.

> **Local is the first step of deploy.** The same model, the same format, the same API:
> LM Studio → `/v1/chat/completions` → production server

## Common questions

- **How is it different from Ollama?** Both use llama.cpp underneath and serve an API. Ollama is more terminal- and container-oriented; LM Studio has a full GUI and also a CLI (`lms`).
- **Does it run without a GPU?** Yes, on the CPU, just slower. 3B to 4B models are usable with only a CPU and 16 GB of RAM.
- **Is a local model as good as ChatGPT?** Not on hard problems. For summarization, extraction, classification and RAG, 9B to 12B models do very well.
- **Can LM Studio be a production server?** For small internal use, it can. For many users, use servers built for it (vLLM, TGI, llama.cpp server), with continuous batching, replicas and monitoring.
- **Does the data go anywhere?** No. Once downloaded, the model runs offline; the [live demo](demo.md) proves it with Wi-Fi turned off.

## References

- LM Studio: [lmstudio.ai/docs](https://lmstudio.ai/docs) (app, `lms` CLI, server)
- llama.cpp: [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- GGUF and quantization: [huggingface.co/docs/hub/gguf](https://huggingface.co/docs/hub/gguf)
- Models: [huggingface.co/lmstudio-community](https://huggingface.co/lmstudio-community)
