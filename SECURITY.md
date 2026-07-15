# Security Policy

## Supported versions

Security fixes are currently provided for the latest `0.1.x` prerelease.

## Reporting a vulnerability

Do not open a public issue for credentials, arbitrary file access, unsafe
model loading, command execution or data disclosure vulnerabilities.

Use GitHub's private vulnerability reporting page:

<https://github.com/chushengzhink/maix-yolo-converter/security/advisories/new>

Include the affected version, reproduction steps, impact and any suggested
mitigation. Do not include real API keys, private datasets or personal model
artifacts. Acknowledgement should arrive within seven days.

## Security boundaries

- API keys are stored through Windows Credential Manager and are not written
  to project configuration or task logs.
- Model loading requires `safetensors` where supported and rejects unsafe
  PyTorch BIN fallback for automatic-annotation models.
- Cloud vision review is disabled by default and requires explicit upload
  confirmation.
- Models, images, datasets and task history remain under the user-selected
  data root unless the user explicitly selects an external input.
- The `v0.1.0` Windows installer is unsigned. Verify its published SHA-256
  before running it and download it only from this repository's Releases.
