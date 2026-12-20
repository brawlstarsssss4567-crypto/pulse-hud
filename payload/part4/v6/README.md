# PULSE DLSS V6 Astra — Foundation Scaffold

This directory contains the first implementation layer for V6. It is deliberately separate from V5.

## Included
- `contracts.py`: runtime capability, frame input, model manifest, safe execution plan, temporal history, training resume and candidate-promotion contracts.
- `test_contracts.py`: standard-library unit tests for the safety and compatibility rules.
- `architecture-manifest.json`: machine-readable module graph, dependencies, tracks, runtime policy and promotion thresholds.
- `contracts.schema.json`: JSON Schema for signed model-package metadata.
- `module-manifest.example.json`: non-deployable example manifest; hashes and signature are placeholders.
- `interfaces.d.ts`: TypeScript contracts for the app/renderer bridge.
- `migration-plan.md`: incremental migration and evidence gates.

## Run locally
```bash
python -m unittest discover -s payload/part4/v6 -p "test_*.py" -v
python -m json.tool payload/part4/v6/contracts.schema.json > /dev/null
python -m json.tool payload/part4/v6/module-manifest.example.json > /dev/null
```

No extra Python dependencies are required. The CI workflow runs only CPU contract tests and JSON parsing.

## Package and validation

This directory is a Python package so the complete contract and architecture-graph test suite can be discovered consistently by CI.

## Important status
This is architecture and contract work, not an already-trained V6 network. There are no V6 weights or claimed image-quality/FPS gains in this directory. The sample manifest is intentionally unsigned and cannot be loaded as a production model.
