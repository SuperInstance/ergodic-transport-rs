# ergodic-transport

Finite Markov chains and ergodic averages: stationary distributions,
ergodicity checks, mixing time, time-vs-ensemble averages, Wasserstein-1
drift on ordered states, and a small set of budget/control helpers built on
top. Dense `f64` matrices, at most `MAX_STATES = 64` states. This is a
teaching-scale implementation of the classical theory, with its
approximations labelled as such below.

## The idea in one paragraph

A Markov chain is a random walk with no memory: from state `i` it moves to
state `j` with probability `P[i][j]`, regardless of how it arrived at `i`.
Run it long enough and two averages agree — the *time average* along one
long trajectory, and the *ensemble average* against the stationary
distribution `π`, the distribution that reproduces itself under one step.
That agreement is ergodicity, and it is what lets you predict long-run
behaviour (average cost, fraction of time in each state) from `π` alone
instead of simulating forever. The questions this crate answers are the
practical ones: what is `π`, is the chain ergodic at all, how long until
the walk forgets its starting state (mixing), and how far is an observed
trajectory from the prediction?

## Mathematics

Let `P` be row-stochastic: `P[i][j] ≥ 0` and each row sums to 1. A
distribution is a row vector `μ`; after one step it is `μP`.

### Stationary distribution

`π` is stationary if `πP = π` and `π` sums to 1 — a left eigenvector of `P`
with eigenvalue 1. `stationary_distribution` computes it by power
iteration: start from the uniform distribution and repeatedly replace
`μ <- μP` (renormalising each step), stopping when the L1 change drops
below `1e-12`, or returning `None` after 100,000 iterations. Convergence is
geometric with ratio given by the second-largest eigenvalue magnitude, so
near-periodic or weakly-connected chains converge slowly or not within the
cap. Note the renormalisation: if rows do not sum to 1, the iteration still
produces *a* normalised fixed point of the renormalised map, which may not
be a stationary distribution of the matrix you supplied. Rows are the
caller's responsibility; `from_flat` checks only shape (`n ≤ 64`, slice
long enough) and panics otherwise.

### Worked example

```text
P = [[0.9, 0.1],
     [0.5, 0.5]]
```

Solving `πP = π`, `π0 + π1 = 1`: from the first component,
`π0 = 0.9π0 + 0.5π1`, so `0.1π0 = 0.5π1`, `π0 = 5π1`, hence
`π = (5/6, 1/6)`. The chain spends five-sixths of its time in state 0 —
intuitive, since state 0 is sticky (leaves with probability 0.1) while
state 1 returns with probability 0.5. The usage example below asserts
exactly this value.

### Ergodicity

A finite chain is ergodic (in the sense used here) iff it is *irreducible*
— every state reachable from every other via positive-probability paths —
and *aperiodic* — the gcd of cycle lengths through a state is 1, so the
walk does not march in lockstep around a cycle. `is_ergodic` checks
irreducibility by breadth-first search on the positive-edge graph and on
its transpose (reachability to and from state 0 suffices), and aperiodicity
by gcd of BFS cycle lengths through state 0. It returns `(bool, String)`
with a human-readable reason. For an ergodic chain, `π` is unique and
`μP^k -> π` for every start `μ`; the ergodic theorem then says time
averages converge to `sum_i π_i f(i)` almost surely.

### Mixing time, as implemented

`mixing_time(epsilon, max_iter)` returns the smallest `k` such that the
total-variation distance `TV(μ_k, π) = (1/2) * sum_i |μ_k[i] - π_i|` is
below `epsilon` — **starting from state 0 only**. The textbook mixing time
maximises over starting states; this implementation does not, so read the
result as "forgetting time from state 0", a lower bound on the true mixing
time. It returns `None` if `π` cannot be computed or the threshold is not
reached within `max_iter`.

### Time averages and the Birkhoff bound, honestly

`ergodic_time_average(trajectory, f)` is `(1/N) sum_t f(x_t)`;
`ergodic_ensemble_average(pi, f)` is `sum_i π_i f(i)`;
`ergodic_check` compares them within a tolerance;
`occupation_measure` is the empirical distribution of a trajectory.

`birkhoff_bound` returns `ceil(var_π(f) / (epsilon^2 * delta))`, the
Chebyshev sample size: for *independent* samples,
`P(|average - mean| ≥ epsilon) ≤ var / (N epsilon^2) ≤ delta`. Markov-chain
samples are not independent — autocorrelation inflates the true variance of
the average by a factor related to the mixing time — so this number is a
heuristic scale for "how long a trajectory", **not** a rigorous guarantee
for chain trajectories. The method on `MarkovChain` uses the cost function
`f(i) = i` (state index), as does `budget_safety_margin`, which returns
`mixing_time * std_π(f)` in those units. If your states are not costs,
these two functions are not about your problem; use the free
`birkhoff_bound(pi, f, eps, delta)` with your own `f`.

### Wasserstein-1 on ordered states

For distributions on ordered states `0..n-1` with unit spacing, the
earth-mover distance has the CDF formula

```text
W1(μ, ν) = sum_i |F_μ(i) - F_ν(i)|
```

where `F` are cumulative distribution functions. `wasserstein_distance`
implements this over the shorter length; for genuine distributions the
final term is zero (both CDFs reach 1). `consumption_drift` is `W1`
between a trajectory's occupation measure and `π` — a single number for
"how far the observed long-run behaviour is from prediction", in state
units. It is only meaningful when state order and spacing mean something.

### Budget and control helpers

`predict_consumption(pi, resources) = sum_i π_i * resources[i]` is the
long-run average consumption; `budget_adequacy` subtracts it from a total
allocation. `control_correction` returns
`-(current_mu[i] - target_pi[i]) * cost[i]` per state.
`lqr_step` is, despite the name, a proportional controller with a
non-negativity clamp —
`max(0, allocation[i] - gain * (allocation[i] - target[i]*cost[i]))` —
not a Riccati-equation LQR solver. Treat these as arithmetic conveniences,
not control theory.

## Install

```toml
[dependencies]
ergodic-transport = "0.1"
```

## Usage

```rust
use ergodic_transport::MarkovChain;

let mut chain = MarkovChain::from_flat(2, &[0.9, 0.1, 0.5, 0.5]);
chain.seed(42);
let pi = chain.stationary_distribution().unwrap();
assert!((pi[0] - 5.0 / 6.0).abs() < 1e-9);
assert!(chain.is_ergodic().0);

let trajectory = chain.simulate(0, 100_000);
assert_eq!(trajectory.len(), 100_000);
let occupation = ergodic_transport::occupation_measure(&trajectory, 2);
assert!((occupation[0] - 5.0 / 6.0).abs() < 0.01);
```

Simulation uses a seeded `SmallRng` held inside the chain: `seed(n)` makes
trajectories reproducible, successive `simulate` calls continue the RNG
stream rather than restarting it, and the randomness is not cryptographic.
`simulate(s0, steps)` panics if `s0` is not a valid state index; if a row
sums to less than the drawn uniform value, the walk stays in place for that
step — another reason rows must actually sum to 1.

## API

| Item | Meaning |
|---|---|
| `MarkovChain::from_flat(n, &flat)` | Row-major `n×n` matrix; panics on `n > 64` or short slice |
| `seed(u64)`, `matrix()`, `matrix_mut()` | RNG control and matrix access |
| `stationary_distribution()` | Power iteration; `None` if not converged in 100k steps |
| `is_ergodic()` | `(bool, reason)` via BFS irreducibility + period gcd |
| `mixing_time(eps, max_iter)` | TV-from-`π` threshold time **from state 0** |
| `birkhoff_bound(eps, delta)`, `budget_safety_margin(eps)` | Chebyshev scale / margin for cost `f(i) = i` (heuristic, see above) |
| `simulate(s0, steps)` | Trajectory of length `steps`, including `s0` |
| `ergodic_time_average`, `ergodic_ensemble_average`, `ergodic_check` | Time vs ensemble averages |
| `occupation_measure`, `wasserstein_distance`, `consumption_drift` | Empirical distribution and W1 drift |
| `control_correction`, `lqr_step`, `predict_consumption`, `budget_adequacy` | Budget arithmetic (proportional control, not Riccati LQR) |

Free functions zip slices and silently stop at the shorter length;
`ergodic_time_average` on an empty trajectory is `NaN` (0/0), and indexing
`f` by a state outside its length panics.

## Complexity

With `n ≤ 64` states: power iteration is `O(n^2)` per step; ergodicity is
`O(n^2)`; mixing time is `O(k n^2)` for `k` steps checked; simulation is
`O(steps * n)` (linear scan of the row's cumulative probabilities). Memory
is a fixed `64×64` `f64` matrix per chain regardless of `n`.

## Limitations

Chains are capped at `MAX_STATES = 64` states with dense `f64` matrices.
`stationary_distribution` is power iteration, so convergence is geometric in
the spectral gap and slow for near-periodic chains. `wasserstein_distance`
is W1 for ordered states `0..n-1` only. Simulation uses a seeded `SmallRng`
for reproducibility; it is not cryptographic randomness. `lqr_control` is a
simple proportional controller with a non-negativity clamp, not a Riccati
solver.

Additionally, from the source: row-stochasticity is not validated;
`mixing_time` starts from state 0 rather than maximising over starts;
`birkhoff_bound` ignores autocorrelation and is not a rigorous sample-size
guarantee for chain trajectories; and several helpers panic or truncate on
mismatched slice lengths instead of returning errors.

## Examples and measured numbers

```bash
cargo run --release --example proving_ground
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

The proving-ground example runs measured scale checks with a deterministic
seed; recorded results are in the repository docs.

## References

- Norris, J. R. *Markov Chains* (Cambridge, 1997) — stationary
  distributions, ergodicity, period.
- Levin, D. A., Peres, Y. & Wilmer, E. L. *Markov Chains and Mixing Times*
  (AMS, 2009) — total variation, coupling, spectral gap.
- Villani, C. *Optimal Transport: Old and New* (Springer, 2009), §6 —
  the CDF formula for W1 on the line.

## Related crates

- [simulated-anneal](https://crates.io/crates/simulated-anneal) — Simulated annealing optimization framework with multiple temperature schedules and strategies
- [heat-spectral](https://crates.io/crates/heat-spectral) — Heat diffusion on graphs — equilibration time, spectral filtering, Fiedler value

## License

MIT
