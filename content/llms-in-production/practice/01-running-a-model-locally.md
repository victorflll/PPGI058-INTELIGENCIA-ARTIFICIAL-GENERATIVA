# 01 · Running a model locally — *Waldsson*

**In:** LM Studio with Qwen3.5-9B and Gemma 4 12B downloaded. **Out:** a model answering on the GPU, offline, reading text and images.

Questions:
1. What does quantization look like in practice?
2. Does a 9B model fit in 8 GB of VRAM, and how fast does it answer?
3. Does it really work without internet?
4. Can the same laptop read images?

> Theory for this page: [LM Studio and the engine](../theory/01-lm-studio-and-the-engine.md) and [What fits on a laptop](../theory/02-what-fits-on-a-laptop.md). Requirements and the sample document are in the [demo setup](setup.md).

## Step 1 · Catalog

Open the model search and look for `qwen3.5`. The same model shows up in several quantizations (Q4_K_M, Q8_0…) with different file sizes: quantization in practice.

## Step 2 · Load Qwen3.5-9B

1. Select `qwen/qwen3.5-9b` and load it with **GPU offload at max**.
2. Check the memory in use (~6 to 7 GB of the 8 GB):

```bash
nvidia-smi
```

The whole model is in VRAM, so it will be fast.

## Step 3 · Summarize in Portuguese

Open a new chat, paste the prompt below and then the [sample document](setup.md):

```text
Resuma a ata abaixo em no máximo 5 tópicos curtos, em português. No final, liste as decisões tomadas com o responsável e o prazo de cada uma.
```

Look at the **tok/s** shown under the answer. The document contains health data: under LGPD it could not go to an external API without a contract. Here nothing left the machine.

### Extra: structured extraction

In the same chat, the "batch data extraction" use case, in a format a system can consume:

```text
Agora extraia da mesma ata um JSON com os campos: data, participantes (lista de nomes), problema, decisoes (lista com descricao, responsavel e prazo) e proxima_reuniao. Responda só com o JSON.
```

## Step 4 · Proof that it is offline

Turn off Wi-Fi in front of the class and send:

```text
Em uma frase: qual foi o principal motivo para manter o processamento local?
```

It keeps answering. Turn Wi-Fi back on afterwards.

## Step 5 · Images with Gemma 4 12B

1. Switch the model to `google/gemma-4-12b-qat`.
2. Attach the chart below and send:

```text
Descreva este gráfico. Quais modelos cabem inteiros numa GPU de 8 GB e quais precisariam usar também a memória RAM?
```

3. Run `nvidia-smi` again: VRAM is almost full, since Gemma 4 12B sits right at the limit.

![Chart sent to Gemma in step 5](../theory/figures/models-chart.png)

*The chart attached in step 5: model sizes against the 8 GB VRAM limit.*

> **Next:** [02 · The model as an API](02-the-model-as-an-api.md) serves this same model over HTTP.
