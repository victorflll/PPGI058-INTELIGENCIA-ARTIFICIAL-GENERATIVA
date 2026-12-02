```markdown
# Engenharia de Concorrência e Sintonia Fina em CPU

Em ambientes puramente baseados em CPU, atender múltiplos usuários simultâneos exige atenção a dois gargalos críticos: **divisão de vCPUs (threads)** e **particionamento do KV Cache na RAM**.

---

## 1. Comparativo de Dimensionamento de Modelos (8 GB RAM)

Quando o Ollama habilita requisições simultâneas, ele aloca **slots independentes de KV Cache** para cada usuário. Modelos maiores estouram a memória rapidamente:

| Modelo | Pesos (GGUF) | RAM Base | KV Cache / Usuário (2048 ctx) | RAM (2 Usuários) | Velocidade Individual (CPU) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`llama3.2:1b`** | **~1,32 GB** | **~1,8 GB** | **~128 MB** | **~2,1 GB (Seguro)** | **~1,5 a 3,0 tokens/s** |
| `llama3.2:3b` | ~2,0 GB | ~3,2 GB | ~320 MB | ~4,0 GB | ~0,5 a 1,0 tokens/s |
| `llama3:8b` | ~4,7 GB | ~6,5 GB | ~800 MB | ~8,1 GB (Risco de OOM) | < 0,2 tokens/s (Inviável) |

### Cálculo de Segurança de Memória
$$\text{RAM Total} = \text{Pesos do Modelo} + (N_{\text{usuários}} \times \text{KV Cache}) + \text{Overhead OS}$$

Para o `llama3.2:1b` com 2 usuários simultâneos:
$$1,32\text{ GB} + (2 \times 128\text{ MB}) + 400\text{ MB} \approx 2,0\text{ GB}$$

Isso mantém o servidor operando em cerca de **25% da capacidade total (8 GB)**, eliminando o risco de *crash* por falta de memória.

---

## 2. As 4 Configurações Críticas do Servidor

| Variável | Valor | Função Técnica |
| :--- | :--- | :--- |
| `OLLAMA_NUM_PARALLEL` | `2` (ou `3`) | Por padrão, o Ollama processa 1 requisição por vez (fila FIFO). Esta variável cria slots paralelos no `llama.cpp`. |
| `OLLAMA_NUM_CTX` | `2048` | O Llama 3.2 suporta até 128k tokens nativamente, o que esgotaria a RAM em segundos. Limitar a 2048 restringe o KV Cache a ~128 MB/slot. |
| `OLLAMA_KEEP_ALIVE` | `5m` | Mantém o modelo residente na RAM por 5 minutos após cada requisição, eliminando o *cold start* (~17 segundos). |
| **Balanceamento de Threads** | 3–4 threads/slot | Evita que 2 requisições disputem 16 threads em 8 vCPUs, prevenindo *Context Switch Thrashing* no escalonador Linux. |
