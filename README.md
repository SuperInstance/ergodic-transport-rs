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

## Corrections in the 0.2 line

The 0.2.0 line changes eight behaviours; each is pinned by a test in
`tests/repair.rs` or by a named unit test in `src/lib.rs`:

1. **The ergodicity test used the wrong cycle length.** The period of a state
   was the gcd of `dist[u] + 1 + dist[j]` over the edges `u -> j`, which is
   the sum of two path lengths rather than the length of the cycle they
   close. A periodic chain could therefore be reported as ergodic. The cycle
   length is now `dist[u] + 1 - dist[j]`, the true cycle length, so
   `is_ergodic` rejects periodic chains. Checked against a plain
   "some power of `P` has no zero entry" test on random chains.
2. **Mixing time is now the worst start, not state 0.** It used to measure
   `TV(μ_k, π)` from state 0 only, which is a lower bound on the textbook
   mixing time. It now takes the maximum over *every* start state, which is
   the textbook definition.
3. **`MarkovChain::birkhoff_bound` no longer assumes independent samples.**
   The old bound was the Chebyshev sample size `var / (ε²δ)`, which is
   wrong for correlated chain samples and asked for far too few steps. It now
   uses the martingale decomposition: with `g` solving
   `(I - P + 1π) g = f - μ`, the mean square error after `N` steps is at
   most `(√(N·v) + R)² / N²`, where `v` is the largest one-step variance
   of `g` and `R` its range. The bound holds from every start state.
   Checked by exact enumeration of the averaging error.
4. **The stationary distribution is computed directly.** It was power
   iteration, which could fail to converge on near-periodic chains and could
   return a fixed point of the *renormalised* map rather than of the matrix
   you supplied. It is now state elimination (Grassmann–Taksar–Heyman), which
   is exact to floating-point precision and needs no iteration cap.
5. **A non-unique stationary distribution is `None`.** If the chain has more
   than one closed class there is no single `π`, and the function says so
   instead of returning one of them.
6. **Row-stochasticity is validated.** `from_flat` used to accept any
   matrix and panic only on a bad shape. It now checks that every entry is
   non-negative and finite and that every row sums to 1 within 1e-9.
7. **Bad input is refused, not fatal.** `from_flat`, `simulate`,
   `occupation_measure`, `wasserstein_distance` and the rest return `None`
   instead of panicking, truncating to the shorter list, or returning
   `NaN`. `simulate` also refuses an invalid start state and a step count
   above `MAX_STEPS = 10_000_000`.
8. **New caps and accessors.** `MAX_STEPS` bounds trajectory length,
   `mixing_time` is checked for at most 100 000 steps, and
   `MarkovChain::is_valid()` reports whether the (possibly edited) matrix
   is still stochastic.

## Mathematics

Let `P` be row-stochastic: `P[i][j] ≥ 0` and each row sums to 1. A
distribution is a row vector `μ`; after one step it is `μP`.

### Stationary distribution

`π` is stationary if `πP = π` and `π` sums to 1 — a left eigenvector of `P`
with eigenvalue 1. `stationary_distribution` computes it *directly*, by state
elimination (Grassmann–Taksar–Heyman): transient states are eliminated one at
a time and the remaining recurrent block is solved in closed form. It
returns `None` when the matrix is not stochastic, and `None` when the chain
has more than one closed class — then there is no single answer to give.
For an irreducible chain the result is exact to floating-point precision, so
there is no convergence cap to trip over. Transient states get weight 0.

`from_flat` validates the matrix before handing it back: `1 ≤ n ≤ 64`, the
slice must have length `n×n`, every entry must be non-negative and finite,
and every row must sum to 1 within 1e-9. Violating any of these gives
`None`, not a panic.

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
— every state reachable from every other via positive-probability paths — and
*aperiodic* — the gcd of cycle lengths through a state is 1, so the walk does
not march in lockstep around a cycle. `is_ergodic` checks irreducibility by
breadth-first search on the positive-edge graph and on its transpose
(reachability to and from state 0 suffices), and aperiodicity by the gcd of
the cycle lengths through state 0, where the length of the cycle closed by
the edge `u -> j` is `dist[u] + 1 - dist[j]`. It returns `(bool, String)`
with a human-readable reason. For an ergodic chain, `π` is unique and
`μP^k -> π` for every start `μ`; the ergodic theorem then says time
averages converge to `sum_i π_i f(i)` almost surely.

### Mixing time, as implemented

`mixing_time(epsilon, max_iter)` returns the smallest `k ≥ 1` such that the
total-variation distance `TV(μ_k, π) = (1/2) * sum_i |μ_k[i] - π_i]` is
below `epsilon` — **worst case over every start state**, which is the
textbook definition. It returns `None` if `π` cannot be computed (no single
stationary distribution) or the threshold is not reached within
`min(max_iter, 100_000)` steps.

### Time averages and the Birkhoff bound, honestly

`ergodic_time_average(trajectory, f)` is `(1/N) sum_t f(x_t)`;
`ergodic_ensemble_average(pi, f)` is `sum_i π_i f(i)`;
`ergodic_check` compares them within a tolerance;
`occupation_measure` is the empirical distribution of a trajectory. All four
return `None` when the inputs do not line up — an empty trajectory, a
state with no `f`, mismatched lengths — instead of returning `NaN` or
silently zipping the shorter list.

There are **two** bounds, and they answer different questions.

The free function `birkhoff_bound(pi, f, eps, delta)` is the textbook
Chebyshev sample size for **independent** samples from `π`:
`N ≥ var_π(f) / (ε² * delta)`. Markov-chain samples are not independent,
so this number is *not* a guarantee for chain trajectories — it is the right
answer only for i.i.d. draws.

`MarkovChain::birkhoff_bound(eps, delta)` is the bound for **chain
trajectories**. It uses the martingale decomposition described in the
corrections list above: it holds from *every* start state, not just state 0.
It is an upper bound and is often far larger than the sample size actually
needed; it is `None` if `eps` or `delta` is not positive or there is no
single stationary distribution. The method on `MarkovChain` uses the cost
function `f(i) = i` (state index), as does `budget_safety_margin`, which
returns `mixing_time * std_π(f)` in those units. If your states are not
costs, these two functions are not about your problem; use the free
`birkhoff_bound(pi, f, eps, delta)` with your own `f`.

### Wasserstein-1 on ordered states

For distributions on ordered states `0..n-1` with unit spacing, the
earth-mover distance has the CDF formula

```text
W1(μ, ν) = sum_i |F_μ(i) - F_ν(i)|
```

where `F` are cumulative distribution functions. `wasserstein_distance`
implements this over the shorter length; for genuine distributions the
final term is zero (both CDFs reach 1). It returns `None` unless both
inputs have the same length, are non-negative and sum to 1 — it will not
silently zip two different-length lists, and it will not normalise your
input for you. `consumption_drift` is `W1` between a trajectory's
occupation measure and `π` — a single number for "how far the observed
long-run behaviour is from prediction", in state units. It is only
meaningful when state order and spacing mean something.

### Budget and control helpers

`predict_consumption(pi, resources) = sum_i π_i * resources[i]` is the
long-run average consumption; `budget_adequacy` subtracts it from a total
allocation. `control_correction` returns
`-(current_mu[i] - target_pi[i]) * cost[i]` per state. `lqr_step` is, despite
the name, a proportional controller with a non-negativity clamp —
`max(0, allocation[i] - gain * (allocation[i] - target[i]*cost[i]))` — not a
Riccati-equation LQR solver. Treat these as arithmetic conveniences, not
control theory. All four return `None` unless the lists have the same
length (and, for `lqr_step`, the gain is finite); they no longer truncate
to the shortest list.

## Install

```toml
[dependencies]
ergodic-transport = "0.2"
```

## Usage

```rust
use ergodic_transport::MarkovChain;

let mut chain = MarkovChain::from_flat(2, &[0.9, 0.1, 0.5, 0.5]).expect("stochastic matrix");
chain.seed(42);
let pi = chain.stationary_distribution().expect("one closed class");
assert!((pi[0] - 5.0 / 6.0).abs() < 1e-9);
assert!(chain.is_ergodic().0);

let trajectory = chain.simulate(0, 100_000).expect("valid start and length");
assert_eq!(trajectory.len(), 100_000);
let occupation = ergodic_transport::occupation_measure(&trajectory, 2).expect("two states");
assert!((occupation[0] - 5.0 / 6.0).abs() < 0.01);
```

Simulation uses a seeded `SmallRng` held inside the chain: `seed(n)` makes
trajectories reproducible, successive `simulate` calls continue the RNG
stream rather than restarting it, and the randomness is not cryptographic.
`simulate(s0, steps)` refuses a start state that is not a state of the
chain, and a step count above `MAX_STEPS`; if a row sums to less than the
drawn uniform value, the walk stays in place for that step.

## API

| Item | Meaning |
|---|---|
| `MarkovChain::from_flat(n, &flat)` | Row-major `n×n` matrix; `None` unless `1 ≤ n ≤ 64`, the slice is `n×n` long, and every row is non-negative and sums to 1 |
| `MarkovChain::is_valid()` | Whether the (possibly edited) matrix is still stochastic |
| `seed(u64)`, `matrix()`, `matrix_mut()` | RNG control and matrix access |
| `stationary_distribution()` | Direct computation by state elimination; `None` if not stochastic or if there is no single closed class |
| `is_ergodic()` | `(bool, reason)` via BFS irreducibility + period gcd |
| `mixing_time(eps, max_iter)` | Worst-start TV-from-`π` threshold time; `None` if there is no single `π` or the threshold is not reached in `min(max_iter, 100_000)` steps |
| `birkhoff_bound(eps, delta)`, `budget_safety_margin(eps)` | Martingale bound on the time average / margin for cost `f(i) = i` |
| `simulate(s0, steps)` | Trajectory of length `steps`, including `s0`; `None` if the matrix is invalid, `s0` is not a state, or `steps > MAX_STEPS` |
| `ergodic_time_average`, `ergodic_ensemble_average`, `ergodic_check` | Time vs ensemble averages |
| `occupation_measure`, `wasserstein_distance`, `consumption_drift` | Empirical distribution and W1 drift |
| `control_correction`, `lqr_step`, `predict_consumption`, `budget_adequacy` | Budget arithmetic (proportional control, not Riccati LQR) |
| `max_constraint_error()` | Worst row-sum deviation from 1.0 |

Every fallible entry point returns `Option`: `None` means the request was
refused — a bad matrix, mismatched lengths, no single stationary
distribution, a step cap exceeded — never a panic, a truncated result or
`NaN`. Indexing `f` with a state outside its length still panics, and so
does `MAX_STATES` overflow in `occupation_measure`.

## Complexity

With `n ≤ 64` states: the stationary distribution is solved directly by
state elimination, `O(n^3)` in the worst case; ergodicity is `O(n^2)`;
mixing time is `O(k n^2)` for `k` steps checked; the martingale bound
solves an `n×n` linear system, `O(n^3)`; simulation is `O(steps * n)`
(linear scan of the row's cumulative probabilities). Memory is a fixed
`64×64` `f64` matrix per chain regardless of `n`.

## Limitations

Chains are capped at `MAX_STATES = 64` states with dense `f64` matrices.
`stationary_distribution` is a direct computation, so it returns the exact
answer or `None`; it does not iterate, and it cannot produce a distribution
for a chain with several closed classes. `wasserstein_distance` is W1 for
ordered states `0..n-1` only. Simulation uses a seeded `SmallRng` for
reproducibility; it is not cryptographic randomness. `lqr_control` is a
simple proportional controller with a non-negativity clamp, not a Riccati
solver. `mixing_time` is checked for at most 100 000 steps, and
`simulate` for at most `MAX_STEPS = 10_000_000` steps.

Additionally, from the source: `MarkovChain::birkhoff_bound` is an upper
bound and is usually far larger than the sample size actually needed;
`budget_safety_margin` is a rule of thumb, not a guarantee; and the
free-function `birkhoff_bound` assumes independent samples, so it must not
be used as a guarantee for chain trajectories.

## Examples and measured numbers

```bash
cargo run --release --example proving_ground
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

The proving-ground example runs measured scale checks with a deterministic
seed; recorded results are in the repository docs.

[demo/](demo/) is a page that runs the crate in a browser: set the chances, then compare the forecast
with a random walk.

## Version history

See [CHANGELOG.md](CHANGELOG.md). Current release: see crates.io.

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
