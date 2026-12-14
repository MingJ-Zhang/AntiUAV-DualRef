#!/usr/bin/env bash
set -euo pipefail

# Run structural unit tests and verify KCA coverage + ARR antisymmetry.
pytest -v tests/
python -m dualref_vqa.engine.cli
