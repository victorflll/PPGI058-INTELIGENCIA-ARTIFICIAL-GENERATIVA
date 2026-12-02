# Live demo

The hands-on part of the presentation, run live in LM Studio on the laptop described in the [theory page](theory.md) (RTX 4060 Laptop, 8 GB of VRAM). It takes 5 to 7 minutes. The demo was presented in Portuguese, so prompts and the sample document stay in Portuguese.

## What you need

- [LM Studio](https://lmstudio.ai) installed, with the `lms` CLI on the `PATH`.
- `lms ls` lists `qwen/qwen3.5-9b` and `google/gemma-4-12b-qat`.
- Laptop **plugged in** (on battery the GPU loses performance).
- A terminal with `nvidia-smi`, `curl` and `jq`.
- The sample document (below) and the chart image used in step 5.

## Step 1 · Catalog

Open the model search and look for `qwen3.5`. The same model shows up in several quantizations (Q4_K_M, Q8_0…) with different file sizes: quantization in practice.

## Step 2 · Load Qwen3.5-9B

1. Select `qwen/qwen3.5-9b` and load it with **GPU offload at max**.
2. Run `nvidia-smi` and check the memory in use (~6 to 7 GB of the 8 GB). The whole model is in VRAM, so it will be fast.

## Step 3 · Summarize in Portuguese

Open a new chat, paste the prompt below and then the sample document:

```text
Resuma a ata abaixo em no máximo 5 tópicos curtos, em português. No final, liste as decisões tomadas com o responsável e o prazo de cada uma.
```

Look at the **tok/s** shown under the answer. The document contains health data: under LGPD it could not go to an external API without a contract. Here nothing left the machine.

Extra, structured extraction in the same chat (the "batch data extraction" use case):

```text
Agora extraia da mesma ata um JSON com os campos: data, participantes (lista de nomes), problema, decisoes (lista com descricao, responsavel e prazo) e proxima_reuniao. Responda só com o JSON.
```

## Step 4 · Proof that it is offline (optional)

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

![Chart sent to Gemma in step 5](figures/models-chart.png)

## Step 6 · The model as an API

Back to Qwen. The LM Studio server listens on `http://localhost:1234` and follows the OpenAI API format.

Start the server and load the model:

```bash
lms server start
lms load qwen/qwen3.5-9b --gpu max
lms ps            # shows the loaded model
```

List the available models:

```bash
curl -s http://localhost:1234/v1/models | jq -r '.data[].id'
```

Chat call:

```bash
curl -s http://localhost:1234/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen/qwen3.5-9b",
    "messages": [
      {"role": "system", "content": "Responda em português, em no máximo duas frases."},
      {"role": "user", "content": "O que é deploy de um modelo de linguagem?"}
    ]
  }' | jq -r '.choices[0].message.content'
```

The same request from a "system": a Python script using only the standard library. It reads the sample document (saved as `texto-para-resumir.md`) and asks for the summary through the API, the same task as step 3, now done by code:

```python
import json, urllib.request

BASE_URL = "http://localhost:1234/v1"   # in production: the inference server address

texto = open("texto-para-resumir.md", encoding="utf-8").read()
corpo = {
    "model": "qwen/qwen3.5-9b",
    "messages": [{"role": "user", "content": "Resuma em 3 tópicos:\n\n" + texto}],
}
req = urllib.request.Request(BASE_URL + "/chat/completions",
                             data=json.dumps(corpo).encode(),
                             headers={"Content-Type": "application/json"})
resposta = json.load(urllib.request.urlopen(req))
print(resposta["choices"][0]["message"]["content"])
print("\ntokens usados:", resposta["usage"]["total_tokens"])
```

The only thing tying this code to the laptop is `BASE_URL`. Change the address and it is in production: **this is a deploy, just on localhost.**

Shut down at the end:

```bash
lms unload --all
lms server stop
```

## Plan B

- **App froze or got slow:** unload the model (`lms unload --all`) and go back to the slides.
- **Short on time:** do only steps 2, 3 and 6. Step 6 is the one that matters most for the topic.
- **Gemma doesn't load for lack of VRAM:** unload Qwen first (`lms unload --all`) or skip to step 6.
- **Wrong or odd answer:** use it. Smaller models make more mistakes, which is one of the limitations of local use.

## Sample document

A fictional meeting record (minutes) about an LLM-based triage assistant. Names and numbers are illustrative. It is used in steps 3, 4 and 6, and it also tells the whole story of this section: a 9B model quantized to 4 bits on an 8 GB laptop, kept local because of LGPD, and moved to a GPU server behind the same OpenAI-compatible API when it needs to scale.

```markdown
# Ata de reunião: assistente de triagem com LLM

> Documento fictício, criado para a demonstração. Nomes e números são ilustrativos.

**Data:** 4 de novembro de 2026 · **Local:** sala de reuniões do Núcleo de Pesquisa em Saúde Digital
**Presentes:** Profa. Helena Duarte (coordenação), Rafael Lima (engenharia), Camila Souza (dados), Dr. Marcos Teixeira (corpo clínico), Juliana Prado (jurídico)

A reunião teve como pauta a proposta de um assistente baseado em modelo de linguagem para apoiar a triagem de pacientes no ambulatório. Hoje a triagem leva em média 14 minutos por paciente, e a equipe de enfermagem relata que boa parte desse tempo é gasta resumindo o histórico do prontuário antes do atendimento. A ideia é que o assistente leia o histórico e entregue um resumo de cinco linhas com alergias, medicamentos em uso e motivo da consulta.

Rafael apresentou um protótipo rodando em um notebook com GPU de 8 GB, usando um modelo aberto de 9 bilhões de parâmetros quantizado em 4 bits. Em 50 prontuários anonimizados, o resumo levou em média 6 segundos e o Dr. Marcos considerou 43 deles corretos, 5 incompletos e 2 com erro relevante: em ambos, o modelo omitiu uma alergia mencionada apenas em uma anotação antiga.

Juliana lembrou que prontuários são dados pessoais sensíveis pela LGPD e que enviá-los a uma API externa exigiria contrato específico com o fornecedor e avaliação de impacto. Por isso, o grupo concordou que **o modelo deve rodar dentro da infraestrutura do hospital**, sem envio de dados para a nuvem.

Camila questionou a escala: o ambulatório atende cerca de 300 pacientes por dia, com picos de 40 por hora. Um notebook não sustenta essa carga com vários enfermeiros usando ao mesmo tempo. Rafael propôs migrar o protótipo para um servidor com GPU dedicada, usando um servidor de inferência com processamento em lote. Como o protótipo já usa uma API compatível com a da OpenAI, a aplicação não precisaria ser reescrita, apenas apontada para o novo endereço.

O Dr. Marcos condicionou o uso a duas regras: o resumo nunca substitui a leitura do prontuário, e alergias devem ser extraídas por uma regra separada, sem depender só do modelo.

**Decisões:**
1. Manter o processamento local, sem API externa.
2. Rafael orça um servidor com GPU até 28 de novembro.
3. Camila monta um conjunto de 200 prontuários anonimizados para avaliação.
4. Piloto com duas enfermeiras em janeiro, com revisão semanal dos erros.

**Próxima reunião:** 2 de dezembro de 2026.
```
