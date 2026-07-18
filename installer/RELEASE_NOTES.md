# Maix YOLO Converter v0.1.3

This is the first public prerelease of the MaixCAM / MaixCAM2 YOLO desktop
workflow.

This update validates all task-specific Python modules, loads PT metadata in
the configured conversion Python, includes dill checkpoint compatibility, and
reuses newer MaixCAM/MaixCAM2 toolchains after capability verification.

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
