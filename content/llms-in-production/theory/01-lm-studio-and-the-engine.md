# LM Studio and the engine underneath

What LM Studio is, which runtime actually executes the model, how inference produces an answer one token at a time, and how quantization makes a 9-billion-parameter model fit on a laptop.

**Main topics**

- LM Studio as the interface: catalog, chat, server and CLI.
- The inference runtime (llama.cpp or MLX) and the GGUF file.
- Prefill, generation, KV cache and tokens per second.
- Quantization and the trade-off between size and quality.

## What is LM Studio?

A free desktop app (Windows, macOS, Linux) to **download, run and serve** LLMs on your own machine, with no account and no API key.

| Piece | What it does |
|---|---|
| Catalog | Searches and downloads models from Hugging Face |
| Chat | Chatbot interface, with attachments |
| Server | API compatible with OpenAI's |
| `lms` CLI | Everything from the terminal, without opening the UI |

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

It loses a little quality and gains about 3× less memory and more speed; Q4_K_M is the most common sweet spot.

- **`Q4_K_M`:** ~4 bits per weight, llama.cpp's "K" method, medium (M) variant.
- **Q8:** more faithful and larger. **Q3/Q2:** smaller and worse.

Production follows the same logic: quantizing to fit in fewer GPUs means lower cost.

> **In practice:** [practice 01](../practice/01-running-a-model-locally.md) shows the same model in several quantizations in the LM Studio catalog, loads Qwen3.5-9B on the GPU, and reads the tok/s under each answer.
