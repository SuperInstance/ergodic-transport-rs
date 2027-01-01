//! Proving ground: deterministic scale checks for ergodic-transport.
//! Seed-identical on every machine; counts/checksums must match bit-for-bit,
//! only wall-clock rates move.
use ergodic_transport::*;
use std::time::Instant;

fn main() {
    // 8-state ring with self-loops: irreducible + aperiodic.
    let n = 8;
    let mut flat = vec![0.0; n * n];
    for i in 0..n {
        flat[i * n + i] = 0.5;
        flat[i * n + (i + 1) % n] = 0.3;
        flat[i * n + (i + n - 1) % n] = 0.2;
    }
    let mut chain = MarkovChain::from_flat(n, &flat).expect("stochastic ring");
    chain.seed(20261226);
    let (ergodic, why) = chain.is_ergodic();
    println!("ergodic={ergodic} ({why})");
    let pi = chain.stationary_distribution().expect("stationary");
    let pi_sum: f64 = pi.iter().sum();
    let pi_dev = pi
        .iter()
        .map(|p| (p - 1.0 / n as f64).abs())
        .fold(0.0, f64::max);
    println!("pi_sum={pi_sum:.15} pi_max_dev_from_uniform={pi_dev:.3e}");
    println!("mixing_time_eps1e-6={:?}", chain.mixing_time(1e-6, 100_000));

    let steps = 10_000_000usize;
    let t = Instant::now();
    let traj = chain.simulate(0, steps).expect("valid start and length");
    let dt = t.elapsed().as_secs_f64();
    let checksum: u64 = traj
        .iter()
        .fold(0u64, |a, &s| a.wrapping_mul(31).wrapping_add(s as u64 + 1));
    let mu = occupation_measure(&traj, n).expect("eight states");
    let drift = consumption_drift(&traj, &pi).expect("same length");
    let mu_dev = mu
        .iter()
        .zip(&pi)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!(
        "steps={steps} secs={dt:.3} steps_per_sec={:.0}",
        steps as f64 / dt
    );
    println!("traj_checksum={checksum} occupation_max_dev={mu_dev:.3e} w1_drift={drift:.3e}");

    let f: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let time_avg = ergodic_time_average(&traj, &f).expect("states in range");
    let ens_avg = ergodic_ensemble_average(&pi, &f).expect("same length");
    println!(
        "time_avg={time_avg:.6} ensemble_avg={ens_avg:.6} abs_diff={:.3e}",
        (time_avg - ens_avg).abs()
    );
    println!(
        "birkhoff_bound_eps0.01_delta0.05={:?}",
        birkhoff_bound(&pi, &f, 0.01, 0.05)
    );
}
