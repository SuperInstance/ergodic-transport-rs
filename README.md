# ergodic-transport-rs

[![License](https://img.shields.io/badge/license-MIT-blue)] [![SuperInstance](https://img.shields.io/badge/SuperInstance-Fleet-purple)] [![GitHub](https://img.shields.io/badge/GitHub-SuperInstance-lightgrey)]



---

Markov chains with up to 64 states: stationary distribution, ergodicity, mixing time, a bound on how far a time average can stray, simulation, and the Wasserstein distance between histograms on a line (not general optimal transport).

## Install

```sh
cargo add ergodic-transport
```

## Quick Start

```rust
use ergodic_transport::MarkovChain;

let chain = MarkovChain::from_flat(2, &[0.7, 0.3, 0.4, 0.6]).expect("rows sum to 1");
let pi = chain.stationary_distribution().expect("one closed class");
assert!((pi[0] - 4.0 / 7.0).abs() < 1e-12);
assert!(chain.is_ergodic().0);
assert_eq!(chain.mixing_time(0.05, 1000), Some(3));
```

## Version history

See [CHANGELOG.md](CHANGELOG.md). Current release: see crates.io.

## About

Part of the [SuperInstance](https://github.com/SuperInstance) fleet ecosystem — a distributed cognitive agent orchestration platform built across ARM64 and x86_64 clusters.

### Related Fleet Repos

- [⏱️ tminus-dispatcher](https://github.com/SuperInstance/tminus-dispatcher) — Temporal heartbeat for agent coordination
- [🔌 tminus-client](https://github.com/SuperInstance/tminus-client) — Client SDK + CLI
- [🌉 fleet-bridge](https://github.com/SuperInstance/fleet-bridge) — A2A dual-transport communication
- [🎼 symphony-runtime](https://github.com/SuperInstance/symphony-runtime) — Cognitive orchestration grammar
- [🧠 composite-headspace](https://github.com/SuperInstance/composite-headspace) — Dual-shell parallel reasoning
- [📡 i2i-bottle-agent](https://github.com/SuperInstance/i2i-bottle-agent) — Inter-agent bottle protocol
- [🧮 constraint-tminus-bridge](https://github.com/SuperInstance/constraint-tminus-bridge) — Constraint networks for agent alignment
- [🎻 symphony-orchestrator](https://github.com/SuperInstance/symphony-orchestrator) — Full stack orchestrator

## License

MIT

---

*🦀 Part of the **SuperInstance Fleet** — The crab inherits the shell. The forge shapes the steel.*
