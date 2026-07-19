# Maix YOLO Converter v0.1.4

This is the first public prerelease of the MaixCAM / MaixCAM2 YOLO desktop
workflow.

This update validates all task-specific Python modules, loads PT metadata in
the configured conversion Python, includes dill checkpoint compatibility, and
reuses newer MaixCAM/MaixCAM2 toolchains after capability verification.

It also discovers arbitrary Pulsar2/tpu-mlir container names by command
capability, supports newer Pulsar2 releases without requiring a fixed 7.0
version, and queues required-action dialogs so they appear promptly.

## Before installing

- The installer is **not Authenticode signed**. Windows SmartScreen may show
  a warning. Verify the accompanying SHA-256 file before running it.
- Installation to the Windows system drive is intentionally blocked. Choose
  a non-system fixed drive.
- Install 64-bit Python 3.10 or newer before first launch. Python 3.10-3.14 are validated by CI.
- Docker Desktop and WSL2 are required only for device conversion toolchains.
- Python packages, model weights and Docker images are not bundled. The
  environment wizard explains and confirms each download.

The installer and uninstaller do not remove the separate user-selected data
root, trained weights, datasets or task history.
