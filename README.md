# MaixCAM / MaixCAM2 YOLO 模型转换桌面工具

[![Windows CI](https://github.com/chushengzhink/maix-yolo-converter/actions/workflows/ci.yml/badge.svg)](https://github.com/chushengzhink/maix-yolo-converter/actions/workflows/ci.yml)
[![Privacy scan](https://github.com/chushengzhink/maix-yolo-converter/actions/workflows/privacy-scan.yml/badge.svg)](https://github.com/chushengzhink/maix-yolo-converter/actions/workflows/privacy-scan.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

这是一个本地桌面“智能调用层”，用于把 `.onnx` / `.pt` YOLO 检测模型转换为 MaixCAM / MaixCAM2 可部署包。

## 功能

- 拖拽或选择 `.onnx` / `.pt` 模型
- 选择目标设备：MaixCAM 或 MaixCAM2
- 自动解析 ONNX 输入、shape、dtype、graph outputs
- 可编辑命令模板：PT 导出、tpu-mlir、Pulsar2
- 后台执行命令并实时显示日志
- 自动生成部署包：模型文件、`.mud`、labels、参数 JSON、命令日志、示例 MaixPy 脚本
- 转换前强制核对模型结构、所选 YOLO 类型和设备输出契约；MaixCAM2 节点不完整时停止转换，不回退到 `output0`
- Windows 启动器优先复用已验证环境，快速启动时不重复导入 PyTorch 或枚举全部 Python 环境
- 序列感知自动标注：EXIF 分段、Grounding DINO 切片候选、本地 SAM2 GPU 双向传播、CLIP 轨迹外观验证和轨迹级审核
- 可选 OpenAI-compatible 视觉 API 类别建议与风险复核（密钥保存在 Windows 凭据管理器）
- 自动导出 YOLO `train/val` 数据集并回填到现有训练流程
- 仅导出已接受轨迹和明确负样本，提供运动/高斯模糊与越界增强，并支持 `best.pt` + SAM2 一致性回标
- 分层本地教程：首次五步引导、页面动态“下一步”和可搜索的完整使用指南
- 增量数据集：向旧标注项目追加图片，或零复制合并多个 YOLO `data.yaml`

## 新手指引

- 首次启动先检测 64 位 Python 3.10+、Docker Desktop、WSL2、磁盘位置和已有工具链，再显示五步任务引导。
- 用户必须明确选择 MaixCAM、MaixCAM2 或两者；应用只准备所选设备，下载前显示预计大小并再次确认。
- 已验证的 Python 环境、镜像和容器直接复用，不重新安装或下载。
- 按 `F1` 或点击顶部“使用指南”可以重新打开教程中心。
- 教程会切换页面并高亮对应控件，但不会自动选择文件、下载模型、训练、导出、转换或删除数据。
- 使用指南可搜索“异常帧、没有框、OOM、续训、找不到 best.pt、合并训练集、Docker”等问题。
- 设置页可以重置各教程的学习进度。

完整推荐流程：

```text
采集图片 -> 自动标注与异常审核 -> 导出 YOLO 数据集
         -> 训练并分析 best.pt -> 转换 MaixCAM/MaixCAM2 -> 部署
```

## 序列自动标注流程

1. 在“数据集标注”页选择图片目录并扫描，默认按相邻拍摄时间不超过 2 秒自动分段。
2. 直接输入中文对象名称和外观描述；应用会在本地自动生成 Grounding DINO 英文检测提示。
3. 每段选择一张清晰帧并手动画框；识别困难时点击“帮我找候选”。
4. 点击“开始自动跟踪本段”，应用自动设置种子并运行 SAM2 双向传播。模型使用 CUDA 推理，视频帧与历史状态存放内存，并以 16 帧滑动窗口限制显存。
5. 向导会展示起始、中间、结束和异常帧；漂移时可在“更多操作”中添加修正种子并局部重跑。
6. 接受整条轨迹后再导出。空图只有明确点击“标记真实负样本”才会写入空标签。

## 面向新电脑安装

1. 安装 [64 位 Python 3.10 或更高版本](https://www.python.org/downloads/windows/)，安装时建议勾选 `Add python.exe to PATH`。本版 CI 完整验证 Python 3.10–3.14。
2. 安装 [Docker Desktop for Windows](https://docs.docker.com/desktop/setup/install/windows-install/) 并启用 [WSL2](https://learn.microsoft.com/windows/wsl/install/)。应用不会静默运行管理员安装器。
3. 从 GitHub Releases 下载 `MaixYoloConverter-Setup-0.2.1.exe` 和同名 `.sha256`，校验后安装到非系统盘。安装器会阻止系统盘目标。
4. 启动器优先复用依赖完整的 64 位 Python 3.10+ 或 Conda 环境；仅在现有环境缺包时，经用户确认后创建 `<data_root>\envs\converter`。CUDA 环境可同时作为默认训练和 SAM2 Python。
5. 在环境向导中选择设备并确认大文件下载。Docker 大文件仍在 C 盘时，向导会先要求迁移 Docker disk image。

设置页提供“深度只读检测”。只有用户点击后才请求一次 UAC，主程序仍以普通权限运行；管理员助手只读取 Docker Desktop/Engine、WSL2、Hyper-V、GPU、磁盘和挂载信息，不拉取镜像或修改系统。已采用的停止容器会自动启动；只有兼容本地镜像时会自动创建带项目内安全挂载的应用专用容器。

`v0.2.1` 安装包尚未使用可信 Authenticode 证书签名，Windows SmartScreen 可能显示警告。只从本仓库 Releases 下载，并执行：

```powershell
Get-FileHash .\MaixYoloConverter-Setup-0.2.1.exe -Algorithm SHA256
Get-Content .\MaixYoloConverter-Setup-0.2.1.exe.sha256
```

两处哈希必须一致。安装包只包含轻量启动器、应用源码和默认配置，不包含 Python、模型、数据集或 Docker 镜像。Windows 安装临时文件、开始菜单快捷方式和卸载注册信息仍可能由系统写入用户配置区。

自动准备流程使用经过测试的工具链版本：MaixCAM 默认使用 `sophgo/tpuc_dev:v3.2` 与 `tpu_mlir==1.28.1`，MaixCAM2 默认使用 Pulsar2 6.0，目标硬件为 `AX620E`。环境检测会按命令能力、目标硬件预检和实际版本复用已安装的更高版本（包括 Pulsar2 7.x 及未来版本），不会因容器名称或版本号不同误报缺失。Python 依赖会根据解释器和平台自动选择兼容 wheel，并记录实际版本；两者都支持官方离线包导入和 SHA-256 校验。

官方教程：[MaixCAM](https://wiki.sipeed.com/maixpy/doc/zh/ai_model_converter/maixcam.html)；[MaixCAM2](https://wiki.sipeed.com/maixpy/doc/zh/ai_model_converter/maixcam2.html)。

开发者可手动安装基础依赖：

```powershell
py -3 -m pip install -r requirements.txt
```

自动标注首次使用还需要安装可选依赖（建议在已有 CUDA Torch 的独立 Conda 环境中执行，避免替换当前 GPU 版 Torch）：

```powershell
conda activate maix-yolo
pip install "transformers>=4.45" "Pillow>=10" "huggingface-hub>=0.25" "keyring>=25" "ctranslate2>=4,<5" "sentencepiece>=0.2,<0.3"
```

模型权重会在首次使用时按需下载到用户选择的 `<data_root>\models`。默认使用官方地址，也可配置镜像或导入本地离线模型。

模型加载强制使用 `safetensors`，不会绕过 Transformers 对不安全 `torch.load` 权重的限制。默认示例筛选模型为 `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`；未配置示例裁剪图时不会下载或加载 CLIP。

中文提示优先使用内置对象/颜色/材质词库；遇到冷门描述时，界面会提示按需安装约 75MB 的离线 CTranslate2 中英翻译包。翻译文本不会上传到网络，英文结果默认隐藏在高级设置中。

## 启动

安装包用户可从开始菜单启动。源码仓库不跟踪编译后的 EXE，可直接运行：

```powershell
.\start_converter.ps1
```

或者先构建约几十 KiB 的轻量启动器：

```powershell
.\build_launcher.ps1
.\MaixYoloConverter.exe
```

卸载可通过 Windows“已安装的应用”执行，也可运行安装目录中的 `unins000.exe`。卸载器只删除程序文件，不删除用户选择的数据根、模型、训练集或历史成果。

## 配置

发行包根目录只携带无机器路径的默认模板。运行配置写入 `<data_root>\config\settings.yaml`；模型、训练、转换、历史、缓存和临时文件均进入用户选择的数据根。应用不会创建 `%LOCALAPPDATA%\MaixYoloConverter` 或 `%APPDATA%\Ultralytics`。

命令模板支持变量：

- `{model_name}`
- `{input_model}`
- `{onnx_path}`
- `{output_dir}`
- `{input_name}`
- `{input_shape}`
- `{output_names}`
- `{input_width}`
- `{input_height}`
- `{labels}`
- `{calib_dir}`
- `{calib_count}`
- `{mud_path}`
- `{device}`

另外工具也提供 `{conda_env}`、`{mean}`、`{scale}`、`{test_image}` 方便模板使用。

## 输出与历史

新数据集默认进入 `maix_yolo_data/outputs/datasets`；模型权重及对应训练、转换工作区进入 `maix_yolo_data/models/yolo`。成功任务会原子写入历史记录，重启 GUI 后仍可继续训练、转换或扩充数据集。

转换任务会创建类似：

```text
outputs/<model_name>_<device>_<timestamp>/
  model.mud
  labels.txt
  conversion_params.json
  command.log
  run_detector.py
  *.cvimodel 或 *.axmodel
```

## 测试

```powershell
python -m pytest
```

完整发布检查还包括：

```powershell
python -m compileall -q src tests
python -m pip check
.\scripts\privacy_scan.ps1
```

## 许可证与第三方组件

本项目采用 [GNU AGPL-3.0](LICENSE)。直接集成的 Ultralytics 使用 AGPL-3.0 或其商业许可证；PySide6、PyTorch、Transformers、转换工具链和下载模型继续受各自上游许可约束。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

仓库和轻量安装包不会重新分发预训练权重、用户数据集、Docker 镜像、tpu-mlir 或 Pulsar2。公开或商业分发训练模型前，请单独确认所使用权重、数据集和工具链的授权。

安全问题请按 [SECURITY.md](SECURITY.md) 私下报告，不要在公开 Issue 中粘贴密钥、私人数据或未脱敏日志。
