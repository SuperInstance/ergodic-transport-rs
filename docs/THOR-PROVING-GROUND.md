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
