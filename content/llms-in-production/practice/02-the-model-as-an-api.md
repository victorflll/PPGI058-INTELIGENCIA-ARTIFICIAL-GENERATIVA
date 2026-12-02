# 02 · The model as an API — *Waldsson*

**In:** Qwen3.5-9B running locally (01). **Out:** the same model served over HTTP, called by `curl` and by a Python client.

Questions:
1. How does another system call a model running on the laptop?
2. What has to change in the code when it goes to production?

> Theory for this page: [From chat to API](../theory/03-from-chat-to-api.md). Requirements and the sample document are in the [demo setup](setup.md).

The LM Studio server listens on `http://localhost:1234` and follows the OpenAI API format.

## Step 1 · Start the server and load the model

```bash
lms server start
lms load qwen/qwen3.5-9b --gpu max
lms ps            # shows the loaded model
```

## Step 2 · List the available models

```bash
curl -s http://localhost:1234/v1/models | jq -r '.data[].id'
```

## Step 3 · Chat call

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

## Step 4 · The same request from a "system"

A Python script using only the standard library. It reads the [sample document](setup.md) (saved as `texto-para-resumir.md`) and asks for the summary through the API: the same task as step 3 of [practice 01](01-running-a-model-locally.md), now done by code. Run it from the folder where the document is.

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

## Step 5 · Shut down

```bash
lms unload --all
lms server stop
```
