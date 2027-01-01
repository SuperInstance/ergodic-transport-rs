// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use ergodic_transport::MarkovChain;
    let chain = MarkovChain::from_flat(2, &[0.9, 0.1, 0.5, 0.5]).expect("stochastic matrix");
    let pi = chain.stationary_distribution().expect("one closed class");
    assert!((pi.iter().sum::<f64>() - 1.0).abs() < 1e-9);
}
