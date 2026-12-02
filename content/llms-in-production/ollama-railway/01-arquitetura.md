# Arquitetura e Fundamentos: LLM em Produção no Railway

Nesta seção, apresentamos a arquitetura utilizada para disponibilizar um modelo de linguagem de código aberto (`llama3.2:1b`) em nuvem PaaS (**Railway**), operando exclusivamente em CPU (8 vCPUs / 8 GB RAM) com segurança, persistência e suporte a múltiplos usuários simultâneos.

> **Serviço em produção:** [open-webui-production-5df40.up.railway.app](https://open-webui-production-5df40.up.railway.app/)  
> **Material de apoio:** [Slides da Apresentação](pdfs/slides-ollama-railway.pdf)

---

## 1. Motivação: Por que Self-Hosting em CPU?

No ecossistema corporativo e acadêmico, depender apenas de APIs proprietárias (OpenAI, Anthropic) impõe restrições de **soberania de dados**, privacidade e previsibilidade de custos. Por outro lado, manter instâncias com GPU dedicada 24/7 na nuvem tem custo elevado.

A inferência de LLMs em CPU é limitada por cálculo matricial ($\approx 2 \times P$ FLOPs por token, onde $P$ é o número de parâmetros) e, principalmente, por **largura de banda de memória (*Memory Bandwidth Bound*)**. Para viabilizar a execução em CPU, utilizamos:

- **Engine `llama.cpp` (via Ollama):** implementação em C/C++ altamente otimizada para instruções vetoriais em CPU.
- **Formato GGUF e Quantização:** reduz a precisão dos pesos (ex.: 16 bits para 8 bits ou 4 bits), cortando o consumo de RAM em mais de 50% sem perda relevante de coerência semântica.

---

## 2. Escolha do Modelo: `llama3.2:1b`

Para uma nuvem de 8 vCPUs e 8 GB de RAM, o modelo **Llama 3.2 1B** (1,23 bilhão de parâmetros da Meta) representa o ponto de equilíbrio (*sweet spot*):

- **Peso em disco (GGUF):** ~1,32 GB
- **RAM em repouso:** ~1,8 GB a 2,0 GB
- **Vantagens:** não satura os canais de memória, entrega streaming fluente em português e suporta múltiplos usuários concorrentes sem risco de *Out Of Memory (OOM)*.

---

## 3. Topologia em Camadas e Segurança

Adotamos o padrão de **microsserviços desacoplados** com **Defesa em Profundidade (*Defense in Depth*)**. Como o Ollama não possui autenticação nativa forte, ele **não é exposto à internet pública**.

```mermaid
flowchart TD
    Client["Cliente Web / Script Python"]
    Gateway["Open WebUI (API Gateway + Frontend)<br/>HTTPS / Bearer Token"]
    Engine["Ollama (Inference Engine)<br/>Rede Privada: ollama.railway.internal:11434"]
    VolWeb["Volume Persistente<br/>/app/backend/data (2 GB)"]
    VolOllama["Volume Persistente<br/>/root/.ollama (10 GB)"]

    Client -->|"HTTPS (Domínio Público)"| Gateway
    Gateway -->|"Private Networking"| Engine
    Gateway <--> VolWeb
    Engine <--> VolOllama
