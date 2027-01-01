# Changelog

## 0.2.0

- The ergodicity test used the wrong cycle length and could call a periodic chain ergodic.
- Mixing time was measured from state 0 only; it is now the worst start.
- `MarkovChain::birkhoff_bound` assumed independent samples and asked for far too few steps.
- The stationary distribution is computed directly, and is `None` when it is not unique.
- Invalid matrices, states and lengths give `None` instead of a panic, a truncated result or NaN; most functions now return `Option`.

## 0.1.3

Textbook documentation release: README rewritten to textbook standard (mathematics, worked examples, API, complexity, limits) verified against the source; no code or API changes.
