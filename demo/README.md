# Demo page

Set the chances that move a boat between port, travelling, fishing and repairs, and compare where it
is predicted to spend its time with where a random walk really spends it.

It is also an example to copy: `src/lib.rs` turns a small table of numbers into a forecast, a walk
and the time until the start no longer matters. It also shows how to build the crate for
WebAssembly, which needs a small stand-in for the system's random numbers.

```sh
rustup target add wasm32-unknown-unknown
./demo/build.sh
python3 -m http.server -d demo/site   # then open http://localhost:8000
```

`cargo test` in this folder checks that the examples show what the page says they show.

The page is published by hand: run the "Demo page" workflow with `publish` ticked. Nothing publishes
it automatically.
