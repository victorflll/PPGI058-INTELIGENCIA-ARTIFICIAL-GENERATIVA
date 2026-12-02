```markdown
# Guia Passo a Passo de Implantação no Railway

Este guia descreve a configuração manual completa dos dois serviços no Railway (Plano Hobby — 8 vCPUs / 8 GB RAM).

> **Alternativa rápida:** também é possível iniciar a partir do [Template Oficial Ollama + Open WebUI](https://railway.com/deploy/ollama-openwebui--ollama-openwebui-or-self-host-your-own-c) em 1 clique.

---

## Etapa 1: Criar o Projeto
1. Acesse o [Dashboard do Railway](https://railway.com/dashboard) e clique em **New Project**.
2. Selecione **Empty Project**.

---

## Etapa 2: Configurar o Serviço `ollama`
1. Clique em **+ Create** → **Docker Image** e informe `ollama/ollama:latest`.
2. Renomeie o serviço para `ollama`.
3. Na aba **Variables**, adicione as variáveis de produção e concorrência:
   ```env
   OLLAMA_HOST=0.0.0.0:11434
   OLLAMA_NUM_PARALLEL=2
   OLLAMA_NUM_CTX=2048
   OLLAMA_KEEP_ALIVE=5m
