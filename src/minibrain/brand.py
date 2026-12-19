"""The single place that holds the user-facing product name.

Decided on 2026-12-19: the product is called Nouslet (Greek "nous", mind, plus the diminutive "-let": a small mind).
Every banner, report header and tier line imports PRODUCT_NAME from here. The Python package (`minibrain`), the Rust
crate (`minibrain-rs`), file names, environment variables (`MINIBRAIN_*`) and wire identifiers keep their old names on
purpose, so existing checkpoints, scripts and peers keep working.
"""

PRODUCT_NAME = "Nouslet"
