# Dataset Layout

Copy `rhea.dataset.example.yml` to `rhea.dataset.yml` to activate the Rhea example. Runtime files
for a configured dataset are stored under `datasets/<name>/`:

```text
datasets/<name>/
  examples/spex/     SPARQL-examples Turtle files
  seed_questions.yml created by import_examples.py
  kg/bootstrap.ttl   created by bootstrap_endpoint_kg.py
  generated/         created by live generation
```

See the top-level `README.md` for the complete setup commands.
