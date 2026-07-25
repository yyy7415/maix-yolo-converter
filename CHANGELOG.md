# Changelog

All notable changes are documented in this file.

## [0.2.3] - 2026-07-25

### Added

- Added a dedicated multi-resolution Windows icon for the launcher, taskbar and
  application windows.

### Changed

- Added a saved-environment fast path to the Windows launcher so normal startup
  no longer enumerates every Conda, PATH and registry Python candidate.
- Split lightweight module validation from the full CUDA/PyTorch probe; normal
  startup reuses cached accelerator metadata while first-time setup retains the
  complete hardware check.

## [0.2.2] - 2026-07-25

### Fixed

- Block conversion when the selected YOLO family does not match the PT or ONNX
  model structure.
- Require the complete official MaixCAM2 output contract: three outputs for
  YOLOv5/YOLOv8/YOLO11 and six one-to-one outputs for YOLO26.
- Remove the unsafe MaixCAM2 fallback to a generic graph output such as
  `output0`, and verify the prepared ONNX graph outputs before Pulsar2 runs.
- Reject manual MaixCAM2 output-node lists that differ from the detected
  model's official ordered recommendation.

## [0.2.1] - 2026-07-20

### Added

- Added an optional UAC-elevated, allowlisted read-only probe for Docker Desktop,
  Docker Engine, WSL2, Windows virtualization features, GPU and disk diagnostics.
- Added v21 deep-probe state, secure nonce-bound reports and project-local atomic persistence.

### Fixed

- Automatically start an adopted stopped toolchain container before validation.
- When only a compatible local image exists, create and start an application-owned
  container with a managed project-data mount; never pull or overwrite user containers.

## [0.2.0] - 2026-07-20

### Changed

- Rebuilt environment detection around one canonical snapshot shared by the
  launcher, setup wizard, settings, training, annotation and conversion pages.
- Added v20 environment state, probe policy, atomic snapshot persistence and
  structured repair actions.
- Reduced the C# launcher to Python process discovery; module, CUDA, model and
  toolchain capability checks now run in the Python probe service.

## [0.1.4] - 2026-07-19

### Fixed

- Discover MaixCAM and MaixCAM2 Docker toolchains by executable capability
  rather than fixed container names or a hard-coded Pulsar2 version.
- Accept newer Pulsar2 releases, including versions whose help output does not
  enumerate AX620E; perform final target validation during the first build.
- Persist the adopted container, actual tool version, executable path and
  capability evidence for subsequent conversions.
- Queue required-action dialogs on the GUI thread, restore/activate the window,
  render the environment dialog before probing, and coalesce duplicate errors.

## [0.1.3] - 2026-07-18

### Fixed

- Parse PT metadata in the configured conversion Python and detect dill plus all task-specific modules before loading.
- Distinguish GUI, conversion, training, analysis and annotation Python capabilities in environment diagnostics.
- Reuse newer tpu-mlir and Pulsar2 containers after real version and command-capability verification instead of requiring fixed container names.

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

[0.1.3]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.1.3
[0.1.4]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.1.4
[0.2.0]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.2.0
[0.2.1]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.2.1
[0.1.2]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.1.2
[0.1.1]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.1.1
[0.1.0]: https://github.com/chushengzhink/maix-yolo-converter/releases/tag/v0.1.0
