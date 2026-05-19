# Naive Polar Quant Implementation

> **Status: naive (initial) implementation.**
> This is a first, deliberately straightforward reference implementation of the
> Polar Quant vector codec. It is meant as a clear, readable starting point for
> understanding the algorithm — **not** as a production-ready, optimized or
> battle-tested library. Expect rough edges, slow paths (pure Python loops,
> per-vector codebook builds, no batching, no SIMD/GPU acceleration), and
> minimal validation. It is intended to be iterated on.

## What it does

A lossy compression codec for real-valued vectors of dimension `dim = 2^k`,
built from three ideas:

1. **Randomized Hadamard rotation** — multiplies the input by a deterministic
   ±1 sign vector (seeded) and applies an orthogonal Fast Walsh–Hadamard
   Transform. This spreads the signal energy and makes the rotated vector
   approximately isotropic Gaussian.
2. **Recursive polar transform** — pairs `(a, b)` are converted into
   `(θ, r) = (atan2(b, a), hypot(a, b))` level by level. Angles are kept; radii
   are passed up the tree until a single top-level scalar radius remains.
3. **Lloyd-Max quantization per level** — each level's angles have a known
   theoretical PDF for isotropic Gaussian inputs; we precompute optimal scalar
   codebooks (centroids + boundaries) once per level and quantize.

The payload is a bit-packed stream of per-level indices, with a small binary
header containing the magic `PLRQ`, dimension, bits-per-level, seed, top
radius, and sizes.

## Layout

- `polar_quant.py` — codec, bit IO, transforms, Lloyd-Max codebook builder.
- `formatting.py` — pretty-printing helpers for compression and reconstruction
  reports.
- `main.py` — demo script: generates a random vector, compresses, serializes,
  deserializes, decompresses, prints stats.
- `polar_quant.md` — per-function notes (in Portuguese).

## Requirements

- Python 3.10+ 
- See `requirements.txt`.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the demo

```bash
python main.py
```

You should see four blocks of output: configuration, compression stats,
payload sizes, and reconstruction error metrics (MSE, RMSE, relative MSE, max
absolute error), followed by a small sample comparison of `x` vs `x_hat`.


## Constraints and known limitations

Because this is the naive version, the following hold:

- Codebooks are rebuilt every time a `PolarQuantVectorCodec` is constructed —
  there is no caching or sharing across instances.
- The Lloyd-Max solver uses a fixed PDF grid (`grid_size`, default 4097) and a
  capped iteration count. It is accurate enough for the demo but not tuned for
  high-bit regimes.
- The FWHT and bit packing are pure Python (with NumPy on the inside) — they
  are not optimized for throughput. Expect this to be slow for very large
  vectors or large batches.
- Single-vector API only. There is no batched `compress_many` /
  `decompress_many`.
- No tests, no benchmarks, no error budget tracking yet.
- Code-level docstrings and comments in `polar_quant.py` are in Portuguese.


## License

Not yet specified.