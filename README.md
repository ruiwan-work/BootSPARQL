# BootSPARQL

BootSPARQL is a local web workbench for generating and validating question-SPARQL pairs against a
live SPARQL endpoint while maintaining a local RDF cache.

## Requirements

- Python 3.9 or newer
- Network access to the configured SPARQL endpoint
- An OpenRouter API key for question generation and LLM-as-Judge scoring

## Install

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Prepare the Rhea example

1. Activate the example configuration:

```bash
cp datasets/rhea.dataset.example.yml datasets/rhea.dataset.yml
```

2. Download the Rhea Turtle example files from:

   https://github.com/sib-swiss/sparql-examples/tree/master/examples/Rhea

3. Place the downloaded `.ttl` files in:

```text
datasets/rhea/examples/spex/
```

4. Import the question-SPARQL examples:

```bash
python import_examples.py \
  --dataset rhea \
  --source datasets/rhea/examples/spex
```

5. Build a small initial RDF cache by executing up to ten imported queries and retrieving bounded
   endpoint neighborhoods:

```bash
python bootstrap_endpoint_kg.py \
  --dataset rhea \
  --max-anchors 10 \
  --checkpoint-every 5
```

Omit `--max-anchors 10` to use all imported examples.

## Configure OpenRouter

```bash
cp .env.example .env
```

Set `OPENROUTER_API_KEY` in `.env`.

## Run

```bash
python -m demo.server --host 127.0.0.1 --port 8765
```

Open http://127.0.0.1:8765.

Generated pairs, endpoint responses, and RDF cache updates are written under `datasets/rhea/`.

## Configure another endpoint

Copy `datasets/rhea.dataset.example.yml` to `datasets/<name>.dataset.yml` and edit the dataset name,
endpoint URL, namespace, and import path. Place compatible SPARQL-examples Turtle files under
`datasets/<name>/examples/spex/`, then run the import and bootstrap commands with
`--dataset <name>`.
