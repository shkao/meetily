# Vendored crates

## silero-rs

Copy of [emotechlab/silero-rs](https://github.com/emotechlab/silero-rs) at
commit `26a6460` (MIT, see `silero-rs/LICENSE`): `src/`, `models/` and the
license only. Upstream pins `ort = "=2.0.0-rc.10"`, which bundles ONNX Runtime
1.22. That runtime cannot run 8-bit `MatMulNBits` models such as Cohere
Transcribe 2.0, and Cargo allows only one `ort-sys` (`links = "onnxruntime"`)
per build, so this copy moves the pin to the `ort` in
`frontend/src-tauri/Cargo.toml`. The root `Cargo.toml` swaps it in with
`[patch."https://github.com/emotechlab/silero-rs"]`.

Drop this copy once upstream supports the same `ort` release.
