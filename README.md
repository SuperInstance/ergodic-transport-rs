# ergodic-transport-rs

[![License](https://img.shields.io/badge/license-MIT-blue)] [![SuperInstance](https://img.shields.io/badge/SuperInstance-Fleet-purple)] [![GitHub](https://img.shields.io/badge/GitHub-SuperInstance-lightgrey)]



---

## Quick Start

```toml
[dependencies]
ergodic-transport = "0.1.2"
```

```rust
use ergodic_transport::MarkovChain;

let mut chain = MarkovChain::from_flat(2, &[0.9, 0.1, 0.5, 0.5]);
chain.seed(42);
let pi = chain.stationary_distribution().unwrap();
assert!((pi[0] - 5.0 / 6.0).abs() < 1e-9);
let trajectory = chain.simulate(0, 100_000);
```

Run the proving-ground example (measured scale checks, deterministic seed):

```bash
cargo run --release --example proving_ground
```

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

## Limitations

Chains are capped at `MAX_STATES = 64` states with dense `f64` matrices.
`stationary_distribution` is power iteration, so convergence is geometric in
the spectral gap and slow for near-periodic chains. `wasserstein_distance`
is W1 for ordered states `0..n-1` only. Simulation uses a seeded `SmallRng`
for reproducibility; it is not cryptographic randomness. `lqr_control` is a
simple proportional controller with a non-negativity clamp, not a Riccati
solver.

## Related crates

- [simulated-anneal](https://crates.io/crates/simulated-anneal) — Simulated annealing optimization framework with multiple temperature schedules and strategies
- [heat-spectral](https://crates.io/crates/heat-spectral) — Heat diffusion on graphs — equilibration time, spectral filtering, Fiedler value

## License

MIT

---

*🦀 Part of the **SuperInstance Fleet** — The crab inherits the shell. The forge shapes the steel.*
