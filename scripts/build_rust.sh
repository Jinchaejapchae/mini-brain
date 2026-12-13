#!/usr/bin/env bash
# CWD-independent build & test helper for the pure-Rust minibrain-rs GGUF runtime.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MANIFEST="${REPO_ROOT}/rust/Cargo.toml"

if ! command -v cargo >/dev/null 2>&1; then
    echo "ERROR: cargo not found on PATH. Install Rust from https://rustup.rs" >&2
    exit 1
fi

MODE="${1:-release}"
case "${MODE}" in
    check)
        cargo fmt --manifest-path "${MANIFEST}" --check
        cargo clippy --manifest-path "${MANIFEST}" --all-targets -- -D warnings
        cargo test --manifest-path "${MANIFEST}"
        ;;
    test)
        cargo test --manifest-path "${MANIFEST}"
        ;;
    debug)
        cargo build --manifest-path "${MANIFEST}"
        echo "RUST_BIN=${REPO_ROOT}/rust/target/debug/minibrain-rs"
        ;;
    release)
        cargo build --release --manifest-path "${MANIFEST}"
        echo "RUST_BIN=${REPO_ROOT}/rust/target/release/minibrain-rs"
        ;;
    *)
        echo "Usage: $(basename "$0") [release|debug|test|check]" >&2
        exit 2
        ;;
esac
