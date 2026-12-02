# From chat to API

How a model running on a laptop becomes an API that other systems can call, why OpenAI compatibility is what connects local development to production, and what still separates the two.

**Main topics**

- The LM Studio local server and its OpenAI-format endpoints.
- Changing the `base_url`: the same code, local or in production.
- Local vs. production, and the limitations of local use.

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

## Why OpenAI compatibility matters for deploy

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

## Limitations of local use

- **Memory:** 8 GB of VRAM limits the size of the model and of the context.
- **Quality:** smaller models make more mistakes and hallucinate more on hard tasks than cloud models.
- **Scale:** a laptop can't serve several simultaneous users with good latency.

For study, prototyping and sensitive data, local use works well.

```mermaid
flowchart LR
  L["💻 LM Studio"] --> A["🔌 /v1/chat/completions"] --> P["🚀 Production server"]
```

**Local is the first step of deploy:** the same model, the same format, the same API.

> **In practice:** [practice 02](../practice/02-the-model-as-an-api.md) starts the server, calls it with `curl`, and runs a Python script whose only link to the laptop is `BASE_URL`.

## Common questions

- **How is it different from Ollama?** Both use llama.cpp underneath and serve an API. Ollama is more terminal- and container-oriented; LM Studio has a full GUI and also a CLI (`lms`).
- **Does it run without a GPU?** Yes, on the CPU, just slower. 3B to 4B models are usable with only a CPU and 16 GB of RAM.
- **Is a local model as good as ChatGPT?** Not on hard problems. For summarization, extraction, classification and RAG, 9B to 12B models do very well.
- **Can LM Studio be a production server?** For small internal use, it can. For many users, use servers built for it (vLLM, TGI, llama.cpp server), with continuous batching, replicas and monitoring.
- **Does the data go anywhere?** No. Once downloaded, the model runs offline; [practice 01](../practice/01-running-a-model-locally.md) proves it with Wi-Fi turned off.
