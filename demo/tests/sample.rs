//! The examples on the page must show what its captions say.
use ergodic_transport_demo::answer;
use serde_json::{json, Value};

/// The examples are read from the page itself, so the two cannot drift apart.
fn run(name: &str, start: u64, steps: u64) -> Value {
    let page = include_str!("../web/index.html");
    let (_, rest) = page.split_once("const DAYS = ").unwrap();
    let days: Value = serde_json::from_str(rest.split_once(";\n").unwrap().0).unwrap();
    answer(&json!({"weights": days[name]["weights"], "start": start, "steps": steps, "seed": 1}))
}

fn widest_gap(a: &Value) -> f64 {
    let list = |k: &str| -> Vec<f64> {
        a[k].as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let pairs = list("predicted").into_iter().zip(list("seen"));
    pairs.map(|(p, s)| (p - s).abs()).fold(0.0, f64::max)
}

#[test]
fn a_long_walk_matches_the_forecast_from_any_start() {
    for start in 0..4 {
        let a = run("ordinary", start, 100_000);
        assert!(widest_gap(&a) < 0.02);
        assert_eq!(a["ergodic"], true);
    }
}

#[test]
fn a_shuttle_never_forgets_its_start_but_its_shares_still_settle() {
    let a = run("shuttle", 0, 10_000);
    assert_eq!(
        (&a["forgets_after"], &a["ergodic"]),
        (&Value::Null, &json!(false))
    );
    assert!(widest_gap(&a) < 0.02);
}

#[test]
fn a_trap_takes_everything() {
    assert_eq!(run("trap", 0, 10)["predicted"], json!([0.0, 0.0, 0.0, 1.0]));
}

#[test]
fn two_closed_halves_have_no_single_forecast() {
    let (a, b) = (run("apart", 0, 1000), run("apart", 2, 1000));
    assert_eq!(a["predicted"], Value::Null);
    assert_eq!((&a["seen"][2], &b["seen"][0]), (&json!(0.0), &json!(0.0)));
}

#[test]
fn odd_input_is_answered_not_a_crash() {
    for q in [
        json!(null),
        json!({"weights": []}),
        json!({"weights": [[0]]}),
        json!({"weights": [[1, 2], [3]]}),
        json!({"weights": [[1]], "start": 99, "steps": 0}),
    ] {
        answer(&q);
    }
}
