# Oppai-rs

![Logo](/resources/Logo.svg)

Oppai-rs (acronym for "OPen Points Artificial Intelligence") is an artificial
intelligence for the game of points, also known as dots. It's the first
superhuman AI for this game.

Its strongest solver, Zero, combines a neural network trained by self-play with
a tree search. It's inspired by [KataGo](https://github.com/lightvector/KataGo),
[KataGoDots](https://github.com/KvanTTT/KataGoDots) and
[Leela Chess Zero](https://github.com/LeelaChessZero/lc0).

You can play with it using [iced module](iced).

## Neural network

The Zero solver needs a trained model. Models are published on Hugging Face:
[kurnevsky/oppai-b10c256nbt](https://huggingface.co/kurnevsky/oppai-b10c256nbt).
The best one to choose is the latest SWA model, i.e. `model_swa_{N}.bpk` with the
highest `N`.

Run with it using:

```sh
cargo run --release --bin oppai-iced -- \
  --solver zero \
  --model model_swa_{N}.bpk \
  --model-config zero-burn/configs/b10c256nbt.json
```

On many GPUs adding the `--half` flag makes it several times faster.

## Testing

You can run test with:

```sh
cargo test
```

If you want to see log output during tests running you can use RUST_LOG
environment variable:

```sh
RUST_LOG=debug cargo test
```

Also if you have nightly rust you can run benchmarks with:

```sh
cargo bench --features bench
```

## License

This project is licensed under AGPL version 3 or (at your option) any later
version. See LICENSE.txt for details.

Copyright (C) 2015-2024 Kurnevsky Evgeny, Vasya Novikov
