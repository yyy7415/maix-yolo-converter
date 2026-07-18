# Changelog

All notable changes are documented in this file.

## [0.1.2] - 2026-07-18

### Fixed

- Resolve conversion and optional dependencies from Python/platform-compatible binary wheels instead of compiling pinned packages from source.
- Record the concrete dependency versions selected on each machine.
- Expand clean Windows validation to Python 3.14.

## [0.1.1] - 2026-07-16

### Changed

- Accept compatible 64-bit Python 3.10 and newer environments instead of requiring Python 3.11 exactly.
- Upgrade the managed conversion environment to PySide6 6.11.1 and ONNX 1.22.0.
- Validate Python 3.10, 3.11, 3.12, and 3.13 on Windows before packaging.

## [0.1.0] - 2026-07-15

### Added

- MaixCAM and MaixCAM2 YOLO conversion workflows.
- Grounding DINO candidate detection, SAM2 sequence propagation and CLIP
  appearance review for YOLO dataset annotation.
- Background dataset export, training, continuation, conversion history and
  incremental dataset merging.
- Device-aware environment setup, local model preparation and searchable
  in-application guidance.
- Project-scoped storage, cache cleanup and privacy scanning.
- Lightweight Windows installer and reproducible GitHub release workflow.

[0.1.2]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.1.2
[0.1.1]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.1.1
[0.1.0]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.1.0
