# Demo setup · LM Studio in practice

A live demo, run in LM Studio on the laptop described in the [theory](../theory/02-what-fits-on-a-laptop.md) (RTX 4060 Laptop, 8 GB of VRAM). Each page builds on the previous one: first the model runs in the app, then the same model is served as an API. The demo was presented in Portuguese, so prompts and the sample document stay in Portuguese.

| # | Page | Presenter | What it shows | Questions answered | Time |
|---|---|---|---|---|---|
| 1 | [01 · Running a model locally](01-running-a-model-locally.md) | Waldsson | catalog, Qwen3.5-9B on the GPU, Gemma 4 12B with images | what does quantization look like in practice · does the model fit in VRAM · does it work offline | ~5 min |
| 2 | [02 · The model as an API](02-the-model-as-an-api.md) | Waldsson | local server, `curl` and a Python client | how does another system call the model · what changes when it goes to production | ~1.5 min |

## How to run

1. Install [LM Studio](https://lmstudio.ai) and open it once. The `lms` CLI comes with it ([CLI docs](https://lmstudio.ai/docs/cli)).
2. Download the two models used in the demo, from the app's model search or with `lms get`:
   - `qwen/qwen3.5-9b` (Q4_K_M, 5.6 GB)
   - `google/gemma-4-12b-qat` (7.0 GB, multimodal)
3. Confirm both are listed:

```bash
lms ls
```

The terminal steps also use `nvidia-smi` (NVIDIA GPUs), `curl`, `jq` and `python3`. The Python client uses only the standard library, so nothing needs to be installed.

## Before class

- Laptop **plugged in**: on battery the GPU loses performance.
- LM Studio open, **no model loaded**, chat font large enough for the projector.
- A terminal open in the folder where the sample document was saved, with `nvidia-smi` ready to run.
- Rehearse once and write down the real tok/s and VRAM of each model, so you never guess a number live.

## If something goes wrong

- **App froze or got slow:** unload the model (`lms unload --all`) and go back to the slides.
- **Short on time:** do only steps 2 and 3 of practice 01, and then practice 02. Practice 02 is the one that matters most for the topic.
- **Gemma doesn't load for lack of VRAM:** unload Qwen first (`lms unload --all`) or skip to practice 02.
- **Wrong or odd answer:** use it. Smaller models make more mistakes, which is one of the limitations of local use.

## Sample document

Save it as `texto-para-resumir.md`. It is a fictional meeting record (minutes) about an LLM-based triage assistant; names and numbers are illustrative. It is used in both practice pages, and it also tells the whole story of this section: a 9B model quantized to 4 bits on an 8 GB laptop, kept local because of LGPD, and moved to a GPU server behind the same OpenAI-compatible API when it needs to scale.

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
