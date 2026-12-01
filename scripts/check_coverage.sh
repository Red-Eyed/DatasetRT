#!/usr/bin/env bash
# Collect instrumented Rust/Python coverage and enforce the shared thresholds.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${1:-check}" in
    check|collect|enforce) mode="${1:-check}" ;;
    *) echo "Usage: bash scripts/check_coverage.sh [check|collect|enforce]" >&2; exit 2 ;;
esac

# Isolate instrumentation from ordinary builds and source its matching toolchain.
export CARGO_TARGET_DIR="$PWD/target/coverage"
coverage_env="$(cargo llvm-cov show-env --sh)"
eval "$coverage_env"

if [[ "$mode" != enforce ]]; then
    uv sync --python 3.11 --extra dev --locked
    cargo llvm-cov clean --workspace
    cargo test --locked
    uv run --python 3.11 --extra dev maturin develop
    uv run --python 3.11 --extra dev pytest -n 2 --cov --cov-fail-under=90 --cov-precision=2 --cov-report=term-missing --cov-report=xml:coverage-python.xml
    cargo llvm-cov report --lcov --output-path coverage-rust.lcov
    cargo llvm-cov report --summary-only
fi

if [[ "$mode" != collect ]]; then
    cargo llvm-cov report --fail-under-lines 90
fi
