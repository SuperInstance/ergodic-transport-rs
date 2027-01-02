//! Compares where a random walk is predicted to spend its time with where it does.
//! The page calls `answer` through the three small functions at the bottom.
use ergodic_transport::{occupation_measure, MarkovChain};
use serde_json::{json, Value};

/// The most states and steps the page asks about.
pub const MAX_STATES: usize = 8;
pub const MAX_STEPS: u64 = 100_000;

// `MarkovChain` asks the system for a random seed when it is made. A bare WebAssembly page has
// no system to ask, so this hands it zeros; `answer` always sets its own seed straight after.
#[cfg(target_arch = "wasm32")]
getrandom::register_custom_getrandom!(no_system_randomness);
#[cfg(target_arch = "wasm32")]
fn no_system_randomness(bytes: &mut [u8]) -> Result<(), getrandom::Error> {
    bytes.fill(0);
    Ok(())
}

/// Turns each row of whole-number weights into chances that add up to 1.
fn chances(weights: &Value) -> Option<(usize, Vec<f64>)> {
    let rows = weights.as_array()?;
    let n = rows.len();
    let mut flat = vec![];
    for row in rows {
        let row: Option<Vec<u64>> = row.as_array()?.iter().map(Value::as_u64).collect();
        let row = row.filter(|r| r.len() == n && r.iter().all(|w| *w <= 1000))?;
        let sum: u64 = row.iter().sum();
        if sum == 0 {
            return None;
        }
        flat.extend(row.iter().map(|w| *w as f64 / sum as f64));
    }
    (1..=MAX_STATES).contains(&n).then_some((n, flat))
}

/// `question` is `{"weights": [[3, 1], [1, 1]], "start": 0, "steps": 1000, "seed": 1}`.
pub fn answer(question: &Value) -> Value {
    let chain = chances(&question["weights"])
        .and_then(|(n, flat)| Some((n, MarkovChain::from_flat(n, &flat)?)));
    let Some((n, mut chain)) = chain else {
        return json!({"error": "every row needs at least one number above zero"});
    };
    let start = question["start"].as_u64().unwrap_or(0) as usize % n;
    let steps = question["steps"]
        .as_u64()
        .unwrap_or(1000)
        .clamp(1, MAX_STEPS) as usize;
    chain.seed(question["seed"].as_u64().unwrap_or(1));
    let walk = chain.simulate(start, steps).unwrap_or_default();
    json!({
        "predicted": chain.stationary_distribution(),
        "seen": occupation_measure(&walk, n),
        // Steps until every start leads to the same forecast, to within one part in a hundred.
        "forgets_after": chain.mixing_time(0.01, 10_000),
        "ergodic": chain.is_ergodic().0,
        "walk": &walk[..walk.len().min(60)],
    })
}

// How the page reaches `answer`: it asks for room, writes a question there as JSON, calls
// `run`, and reads back a length (four bytes, little-endian) followed by JSON.

/// Room for `len` bytes, to be handed to `run` with the same `len`.
#[no_mangle]
pub extern "C" fn room(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// # Safety
/// `text` and `len` must come from one call of `room`, and are used up here.
#[no_mangle]
pub unsafe extern "C" fn run(text: *mut u8, len: usize) -> *mut u8 {
    let bytes = Box::from_raw(std::ptr::slice_from_raw_parts_mut(text, len));
    let question = serde_json::from_slice(&bytes).unwrap_or_default();
    let answer = answer(&question).to_string();
    let mut out = (answer.len() as u32).to_le_bytes().to_vec();
    out.extend_from_slice(answer.as_bytes());
    Box::into_raw(out.into_boxed_slice()).cast()
}

/// # Safety
/// `text` must come from `room` or `run`, and `len` must be its full length.
#[no_mangle]
pub unsafe extern "C" fn give_back(text: *mut u8, len: usize) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(text, len)));
}
