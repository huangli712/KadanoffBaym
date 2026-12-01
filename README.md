# KadanoffBaym

The `KadanoffBaym` library implements the basic operations and numerical
algorithms for contour-ordered Green's functions (i.e. non-equilibrium
Green's functions), and a minimal dynamical mean-field theory engine for
strongly correlated systems in non-equilibrium states.

The numerical results are validated pointwise against the reference data
under `data/`.

## Layout

- `src/` — the library (single crate, zero dependencies,
  `#![forbid(unsafe_code)]`): complex/matrix/LU/eigensolver/expm
  numerics, contour-ordered Green's function containers, convolution
  kernels and drivers, Fourier/Matsubara transforms, Dyson/VIE2 solvers,
  moving-window (truncated) propagation, steady-state and
  pseudo-particle families, plain-text IO.
- `tests/` — the integration test suite (including reference-data
  comparisons).
- `examples/` — the tutorial programs: Hubbard
  chain 2B/GW/TPP, Falicov-Kimball Bethe, Holstein Bethe/impurity (Migdal/uMig,
  normal and Nambu), steady-state and truncated DMFT, GW with the
  Peierls phase, plus the `validate` and `bench` drivers.
- `util/` — the reference-data IO (`ref 1` files: reader, writer and
  schema constants) shared by `tests/` and `examples/validate`;
  test-only helpers live in `tests/util/`, example-only helpers (TOML
  subset parser, configuration, text output, iteration loops) in
  `examples/util/`.
- `data/` — the reference data (`data/test`, `data/tutor`).

## Build and test

```
cargo build --release --examples   # library + all examples
cargo test                         # quick suite (559 tests)
KB_TEST_PROFILE=release cargo test --release   # release suite (order gates)
```

## Validation against the reference data

```
cargo build --release --examples
./target/release/examples/validate          # runs every example and
                                            # compares with data/tutor
```

The integration tests also compare pointwise with the remaining
`data/test` files (reference `ref 1` files of the Fourier,
steady-state, moving-window and pseudo-particle solvers); the
convolution kernels are checked against closed forms.

## Benchmarks

```
./target/release/examples/bench --profile=quick
```

## Version

v0.7.4 (Rust implementation)

## License

GNU General Public License Version 3
