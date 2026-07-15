# Third-Party Notices

Maix YOLO Converter is licensed under the GNU Affero General Public License
version 3. The project integrates with or can install third-party software.
Those components remain subject to their own licenses.

## Python runtime dependencies

The lightweight installer does not bundle these packages. The application
prepares them in a user-selected Python environment when required.

| Component | Upstream license | Purpose |
| --- | --- | --- |
| Ultralytics | AGPL-3.0 or Ultralytics Enterprise | YOLO training, inference and PT export |
| PySide6 / Qt for Python | LGPL-3.0, GPL-3.0 or commercial | Desktop GUI |
| PyTorch / torchvision | BSD-3-Clause | Model execution |
| Transformers | Apache-2.0 | Grounding DINO, CLIP and SAM2 loading |
| ONNX | Apache-2.0 | Model graph parsing |
| NumPy | BSD-3-Clause | Numerical processing |
| Matplotlib | PSF-based license | Training charts |
| Pillow | HPND | Image processing |
| PyYAML | MIT | Configuration files |
| Jinja2 | BSD-3-Clause | Generated deployment files |
| Pydantic | MIT | Configuration validation |
| huggingface-hub / safetensors | Apache-2.0 | Safe model download and loading |
| CTranslate2 | MIT | Local translation runtime |
| SentencePiece | Apache-2.0 | Translation tokenization |
| keyring / truststore | MIT | Credential storage and TLS integration |

Refer to each installed distribution's metadata and upstream repository for
the complete license text and the version-specific terms.

## External conversion toolchains

SOPHGO tpu-mlir, AXERA Pulsar2, Docker Desktop, WSL2 and their container
images are not distributed by this repository or its installer. The setup
wizard links to their official distribution channels. Installation and use
are governed by the corresponding upstream license and service terms.

## Downloaded models and datasets

YOLO pretrained weights, Grounding DINO, SAM2, CLIP and translation model
files are downloaded only after user confirmation or imported by the user.
They are not part of the source repository or release installer. Model,
dataset and generated-weight licenses must be reviewed separately before
redistribution or commercial use.

## Installer tooling

The Windows setup executable is produced with Inno Setup. Inno Setup remains
subject to its own license: <https://jrsoftware.org/files/is/license.txt>.
