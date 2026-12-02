```markdown
# Custos Reais, Troubleshooting e Perguntas Frequentes

## 1. Análise de Custos Reais no Railway

O Railway utiliza cobrança estritamente por consumo real (por minuto de uso de vCPU e RAM), além de uma taxa base no plano Hobby (US$ 5/mês que inclui US$ 5 em créditos).

### Métricas Reais Registradas no Projeto

| Recurso | Consumo Acumulado | Tarifa Unitária | Custo Real |
| :--- | :--- | :--- | :--- |
| **Memória RAM** | 14.848,30 GB-minuto | $0,000231 / GB / minuto | **$3,4371** |
| **CPU (vCPU)** | 1.697,41 vCPU-minuto | $0,000463 / vCPU / minuto | **$0,7858** |
| **Egress (Rede)** | 0,03 GB | $0,05 / GB | **$0,0013** |
| **Total Atual** | — | — | **$4,21** |

- **Projeção mensal estimada (se mantido ativo):** $7,85 ($6,51 RAM + $1,33 CPU).
- **Custo de uma apresentação (6h a 8h de uso):** ~$0,35 a $0,80.
- **Observação de FinOps:** a **memória RAM** representa mais de 80% do custo total, superando o custo de CPU. Ao encerrar testes ou aulas, pausar ou remover os serviços interrompe imediatamente a cobrança.

![Resumo de uso atual no Railway](figures/railway-usage-summary.png)
![Detalhamento de custos por recurso no Railway](figures/railway-cost-details.png)

---

## 2. Diagnóstico de Falhas (Troubleshooting)

1. **OOM Killer (`signal: killed`) no Plano Gratuito (1 GB RAM):**
   - *Causa:* os pesos do `llama3.2:1b` (~1,32 GB) excedem o limite de 1 GB de RAM, levando o kernel Linux a encerrar o processo.
   - *Solução:* migração para o plano Hobby (8 GB RAM) e limitação de contexto com `OLLAMA_NUM_CTX=2048`.
2. **CPU Throttling em Contêineres Compartilhados:**
   - *Causa:* estrangulamento de cota CFS em planos gratuitos, elevando o tempo de resposta para mais de 3 minutos.
   - *Solução:* uso de 8 vCPUs no plano Hobby com ajuste balanceado de paralelismo (`OLLAMA_NUM_PARALLEL=2`).

---

## 3. Perguntas Frequentes (FAQ)

**Por que não usar vLLM ou Hugging Face TGI em vez do Ollama?**  
O vLLM e o TGI são otimizados para clusters com GPU (CUDA / PagedAttention em VRAM). Para inferência puramente em CPU x86_64, o núcleo `llama.cpp` do Ollama é a alternativa mais eficiente, explorando instruções vetoriais (como AVX2) sem overhead de frameworks pesados.

**Qual é o limite prático de usuários simultâneos nessa arquitetura?**  
Com 8 vCPUs e 8 GB de RAM em CPU pura, o limite recomendado é de **2 a 4 usuários simultâneos**. Acima disso, a taxa cai para menos de 1 token/s por usuário; para escalar além desse patamar, é necessário adotar réplicas horizontais ou nós com GPU.

**Por que usar o Open WebUI como Gateway em vez de criar uma API em FastAPI?**  
O Open WebUI entrega simultaneamente uma interface web pronta para usuários finais e um **API Gateway** completo com Bearer Token, RBAC, histórico auditável e compatibilidade nativa com o SDK da OpenAI, economizando semanas de desenvolvimento.
