# Proving ground — ergodic-transport

Measured 2026-12-26 on two devices with seed-identical inputs
(`cargo run --release --example proving_ground`). Deterministic
counts/checksums match bit-for-bit across devices; only rates move.
Rates are single-run wall-clock on shared machines — indicative, not
benchmarks. Invariants/counts are exact.

## Jetson AGX Thor (ARM64)

```
steps=10000000 secs=0.102 steps_per_sec=98331845
traj_checksum=4655263882275916374 occupation_max_dev=5.327e-4 w1_drift=2.540e-3
time_avg=3.502380 ensemble_avg=3.500000 abs_diff=2.380e-3
mixing_time_eps1e-6=Some(87) birkhoff_bound_eps0.01_delta0.05=Some(1050000.0)
```

## ProArt WSL (x86_64, RTX 4050 host)

```
steps=10000000 secs=0.131 steps_per_sec=76369700
traj_checksum=4655263882275916374 occupation_max_dev=5.327e-4 w1_drift=2.540e-3
time_avg=3.502380 ensemble_avg=3.500000 abs_diff=2.380e-3
```

## Reproduce

```bash
cargo test --release
cargo run --release --example proving_ground
```

Measured 2026-12-26 evening on the Jetson AGX Thor GPU (98% util),
PyTorch float64, harness `thor_math_queue.py` in freecps-rs `gpu/`
(`exp_ergodic`), receipts `~/thor-gpu-math/results.jsonl` on the Thor.

Ornstein-Uhlenbeck transport, exact-discretization steps
(theta=1.3, sigma=0.7, dt=0.01), invariant moments accumulated over the
second half of each run. Theory: invariant mean 0,
variance sigma^2/(2 theta) = 0.188462.

| particles | steps | wall | particle-steps/s | invariant mean | invariant var |
|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 2,000 | 1.71 s | 1.17e9 | 3.4e-4 | 0.188406 |
| 4,000,000 | 1,000 | 3.77 s | 1.06e9 | 2.2e-4 | 0.188479 |

Invariant variance matches theory to 3e-4 relative at 1M particles and
9e-5 at 4M — the transport preserves its invariant measure at scale,
at >1e9 particle-steps/s.
