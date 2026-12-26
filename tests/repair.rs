use ergodic_transport::*;

fn random_chain(seed: &mut u64, n: usize) -> (Vec<f64>, MarkovChain) {
    let mut next = move || {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    };
    let mut p = Vec::new();
    for i in 0..n {
        let mut row: Vec<f64> = (0..n)
            .map(|_| {
                if next() % 2 == 0 {
                    0.0
                } else {
                    (next() % 9 + 1) as f64
                }
            })
            .collect();
        if row.iter().sum::<f64>() == 0.0 {
            row[(i + 1) % n] = 1.0;
        }
        let total: f64 = row.iter().sum();
        p.extend(row.iter().map(|x| x / total));
    }
    let chain = MarkovChain::from_flat(n, &p).unwrap();
    (p, chain)
}

/// Plain definition: some power of P has no zero entry.
fn primitive(n: usize, p: &[f64]) -> bool {
    let step: Vec<bool> = p.iter().map(|&x| x > 0.0).collect();
    let mut m = step.clone();
    for _ in 0..n * n {
        if m.iter().all(|&x| x) {
            return true;
        }
        m = (0..n * n)
            .map(|c| (0..n).any(|k| m[c / n * n + k] && step[k * n + c % n]))
            .collect();
    }
    false
}

#[test]
fn ergodicity_and_stationarity_match_plain_checks() {
    let mut seed = 0x2545F4914F6CDD1D;
    for round in 0..2000 {
        let n = 2 + round % 5;
        let (p, chain) = random_chain(&mut seed, n);
        assert_eq!(chain.is_ergodic().0, primitive(n, &p), "{n} {p:?}");
        if let Some(pi) = chain.stationary_distribution() {
            for j in 0..n {
                let flow: f64 = (0..n).map(|i| pi[i] * p[i * n + j]).sum();
                assert!((flow - pi[j]).abs() < 1e-12, "{p:?}");
            }
        }
    }
}

/// Exact chance that the average of the state index misses `mu` by `eps` or
/// more after `steps` steps, by summing over every possible total.
fn miss(n: usize, p: &[f64], start: usize, steps: usize, mu: f64, eps: f64) -> f64 {
    let width = steps * (n - 1) + 1;
    let mut dist = vec![0.0; n * width];
    dist[start * width + start] = 1.0;
    for _ in 1..steps {
        let mut new = vec![0.0; n * width];
        for i in 0..n {
            for total in 0..width {
                let mass = dist[i * width + total];
                if mass > 0.0 {
                    for j in 0..n {
                        if p[i * n + j] > 0.0 {
                            new[j * width + total + j] += mass * p[i * n + j];
                        }
                    }
                }
            }
        }
        dist = new;
    }
    dist.iter()
        .enumerate()
        .filter(|(c, _)| ((c % width) as f64 / steps as f64 - mu).abs() >= eps)
        .map(|(_, m)| m)
        .sum()
}

#[test]
fn the_step_bound_holds_from_every_start() {
    let mut seed = 0x9E3779B97F4A7C15;
    let mut checked = 0;
    for round in 0..200 {
        let n = 2 + round % 3;
        let (p, chain) = random_chain(&mut seed, n);
        let Some(bound) = chain.birkhoff_bound(0.3, 0.2) else {
            continue;
        };
        if bound > 600.0 {
            continue;
        }
        let pi = chain.stationary_distribution().unwrap();
        let mu: f64 = pi.iter().enumerate().map(|(i, p)| p * i as f64).sum();
        for start in 0..n {
            assert!(miss(n, &p, start, bound as usize, mu, 0.3) <= 0.2, "{p:?}");
        }
        checked += 1;
    }
    assert!(checked > 50, "{checked}");
}

#[test]
fn worst_start_and_bad_input() {
    let p = [0.34, 0.33, 0.33, 0.001, 0.999, 0.0, 0.001, 0.0, 0.999];
    let mut chain = MarkovChain::from_flat(3, &p).unwrap();
    assert!(chain.mixing_time(0.05, 100_000).unwrap() > 100);
    assert_eq!(chain.simulate(64, 1), None);
    assert_eq!(chain.simulate(0, usize::MAX), None);
    assert!(MarkovChain::from_flat(2, &[0.5, 0.4, 0.5, 0.5]).is_none());
    assert_eq!(wasserstein_distance(&[1.0], &[0.0, 1.0]), None);
    assert_eq!(ergodic_time_average(&[], &[1.0]), None);
}
