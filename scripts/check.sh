#!/usr/bin/env bash
# Run the same validation locally and on GitHub before accepting a change.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv sync --python 3.11 --extra dev --locked
uv run --python 3.11 --extra dev ruff format --check dataset_rt tests scripts
cargo fmt --check
uv run --python 3.11 --extra dev ruff check dataset_rt tests scripts
uv run --python 3.11 --extra dev scripts/check_precise_types.py
uv run --python 3.11 --extra dev pyrefly check
uv run --python 3.11 --locked --only-group docs scripts/sync_api_docs.py --check
uv run --python 3.11 --locked --only-group docs mkdocs build --strict
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
uv run --python 3.11 --extra dev maturin develop
uv run --python 3.11 --extra dev pytest
