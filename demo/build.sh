#!/bin/sh
# Builds the page into demo/site. Then: python3 -m http.server -d demo/site
# Needs: rustup target add wasm32-unknown-unknown
set -eu
cd "$(dirname "$0")"
cargo build --release --target wasm32-unknown-unknown
rm -rf site && mkdir site
cp web/index.html site/
cp "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/ergodic_transport_demo.wasm" site/demo.wasm
