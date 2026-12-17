//! End-to-end integration tests constructing synthetic Llama GGUF v3 binaries in all
//! supported tensor types (F32, F16, Q8_0, Q4_0) and testing library + CLI behavior.

mod board;
mod common;
mod core;
mod hub_mcp;
mod server;
mod server_security;
