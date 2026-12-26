# Contributing to Momijo

We welcome carefully scoped bug fixes, performance improvements, native Mojo tests and documentation changes for the implemented `momijo.tensor_light` engine and shared tooling. The independent `momijo.tensor` engine is not present in this snapshot; `tests/tensor/smoke_cpu.mojo` is preserved for its future restoration.

1. Open an issue specifying the API or performance contract, relevant engine (`tensor_light` today, or the future `tensor` engine) and supported device.
2. Keep tensor engines independent. Do not introduce `tensor` / `tensor_light` implementation imports, implicit conversions or `*_light` versions of the reserved application domains.
3. Add **only Mojo** programming-language source (`.mojo`); YAML, TOML and Markdown are allowed for CI, packaging and documentation. Do not add Python, Rust, shell-script files, JavaScript or other language implementations to Momijo.
4. Keep the MIT SPDX copyright/license header and accurate `# Module:`/`# Source:` lines on edited `.mojo` files.
5. Run `pixi run test-smoke`, `pixi run test-tensor-light` and `pixi run test-all`, as well as `pixi run package` for packaging changes. `pixi run test-tensor` reports `NOT RUN` while `momijo.tensor` is absent. If the toolchain is unavailable, state **NOT RUN** rather than implying a pass.
6. Include independently checked correctness and numerical edge cases. If benchmark sources are added later, include a comparable benchmark with an explicit hardware/precision/timing methodology.
7. Document public API changes and snapshot-scope updates in [CHANGELOG.md](CHANGELOG.md).

See [README.md](README.md) for current requirements, commands and limitations, and do not modify the preserved `tests/tensor/` suite to bypass the absent `momijo.tensor` package.
