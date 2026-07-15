from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol

from ..storage import ProjectStorageLayout

TRANSLATION_PACKAGE_URL = "https://argos-net.com/v1/translate-zh_en-1_9.argosmodel"
TRANSLATION_PACKAGE_SIZE = 74_481_402
TRANSLATION_PACKAGE_SHA256 = "62e7af5a3a48b530e47b7b3e5c78c2de79073ecd815750d2bf3ab35b4a67da2d"
TRANSLATION_PACKAGE_NAME = "translate-zh_en-1_9.argosmodel"


class TranslationError(RuntimeError):
    pass


class TranslationModelRequired(TranslationError):
    def __init__(self, source_text: str) -> None:
        super().__init__("该描述包含内置词库未覆盖的词，请安装本地中文翻译组件（约 75MB）")
        self.source_text = source_text


TranslationBackendName = Literal["glossary", "ctranslate2", "manual"]


@dataclass(frozen=True)
class TranslationResult:
    prompt: str
    backend: TranslationBackendName
    source_text: str


class PromptTranslator(Protocol):
    def translate(self, name: str, description: str = "") -> TranslationResult: ...


OBJECTS: tuple[tuple[str, str], ...] = (
    ("乒乓球", "ping pong ball"), ("篮球", "basketball"), ("足球", "soccer ball"),
    ("网球", "tennis ball"), ("羽毛球", "shuttlecock"), ("玩具球", "toy ball"),
    ("安全帽", "safety helmet"), ("矿泉水瓶", "water bottle"), ("遥控器", "remote control"),
    ("手机", "mobile phone"), ("键盘", "keyboard"), ("鼠标", "computer mouse"),
    ("杯子", "cup"), ("瓶子", "bottle"), ("盒子", "box"), ("卡片", "card"),
    ("扑克牌", "playing card"), ("人", "person"), ("小球", "ball"), ("球", "ball"),
    ("猫", "cat"), ("狗", "dog"), ("汽车", "car"), ("自行车", "bicycle"),
)

COLORS: tuple[tuple[str, str], ...] = (
    ("粉蓝色", "pink and blue"), ("粉红色", "pink"), ("粉色", "pink"), ("蓝色", "blue"), ("红色", "red"),
    ("绿色", "green"), ("黄色", "yellow"), ("紫色", "purple"), ("橙色", "orange"),
    ("白色", "white"), ("黑色", "black"), ("灰色", "gray"), ("棕色", "brown"),
)

ATTRIBUTES: tuple[tuple[str, str], ...] = (
    ("非常小", "very small"), ("很小", "very small"), ("小型", "small"), ("小", "small"),
    ("大型", "large"), ("很大", "large"), ("大", "large"), ("圆形", "round"),
    ("塑料", "plastic"), ("金属", "metal"), ("木制", "wooden"), ("毛绒", "plush"),
    ("玩具", "toy"), ("透明", "transparent"), ("模糊", "motion-blurred"),
)

FILLER = (
    "这是一个", "这是一只", "这是一张", "这是", "图片中的", "照片中的", "画面中的",
    "一个", "一只", "一张", "一辆", "目标", "物体", "对象", "的", "颜色",
)


def _article(phrase: str) -> str:
    return "an" if phrase[:1].lower() in "aeiou" else "a"


def normalize_detection_prompt(value: str) -> str:
    text = value.strip().lower()
    text = re.sub(r"^(this|that)\s+(is|looks like)\s+", "", text)
    text = re.sub(r"^(there is|there are)\s+", "", text)
    text = re.sub(r"\s+", " ", text).strip(" .,!?:;\"'")
    if not text:
        raise TranslationError("翻译结果为空")
    if not re.match(r"^(a|an|the|one|two|three|several)\b", text) and not re.search(r"\b(parts|objects|items|components)\b", text):
        text = f"{_article(text)} {text}"
    return text


def glossary_prompt(name: str, description: str = "") -> str | None:
    source = description.strip() or name.strip()
    if description.strip() and not any(chinese in source for chinese, _english in OBJECTS):
        source = f"{source} {name.strip()}".strip()
    remaining = source
    for filler in FILLER:
        remaining = remaining.replace(filler, "")

    noun = ""
    noun_zh = ""
    for chinese, english in OBJECTS:
        if chinese in remaining:
            noun, noun_zh = english, chinese
            remaining = remaining.replace(chinese, "", 1)
            break
    if not noun:
        return None

    adjectives: list[str] = ["small"] if noun_zh == "小球" else []
    for table in (ATTRIBUTES, COLORS):
        for chinese, english in table:
            if chinese in remaining:
                if english not in adjectives:
                    adjectives.append(english)
                remaining = remaining.replace(chinese, "")
    remaining = re.sub(r"[\s，。；、,.!?！？：:()（）\-_]", "", remaining)
    # The noun may also be repeated in the description and display name.
    remaining = remaining.replace(noun_zh, "")
    if remaining:
        return None
    phrase = " ".join([*adjectives, noun])
    return normalize_detection_prompt(phrase)


def default_translation_cache() -> Path:
    return ProjectStorageLayout.current().annotation_models / "translation" / "zh_en_1_9"


class LocalCTranslate2Backend:
    def __init__(self, cache_dir: Path | None = None) -> None:
        self.cache_dir = cache_dir or default_translation_cache()
        self._translator = None
        self._sentencepiece = None

    @property
    def model_available(self) -> bool:
        return (
            (self.cache_dir / "sentencepiece.model").is_file()
            and (self.cache_dir / "model" / "config.json").is_file()
            and (self.cache_dir / "model" / "model.bin").is_file()
        )

    @staticmethod
    def _verify_package(path: Path) -> None:
        if path.stat().st_size != TRANSLATION_PACKAGE_SIZE:
            raise TranslationError(
                f"翻译包大小校验失败：期望 {TRANSLATION_PACKAGE_SIZE:,}，实际 {path.stat().st_size:,}"
            )
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != TRANSLATION_PACKAGE_SHA256:
            raise TranslationError("翻译包 SHA-256 校验失败，文件可能损坏或被替换")

    def install_package(self, package_path: Path) -> Path:
        package_path = Path(package_path)
        self._verify_package(package_path)
        allowed_suffixes = {
            "metadata.json", "sentencepiece.model", "model/config.json",
            "model/model.bin", "model/shared_vocabulary.json",
        }
        parent = self.cache_dir.parent
        parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix="translation-", dir=parent))
        try:
            with zipfile.ZipFile(package_path) as archive:
                matched: set[str] = set()
                for info in archive.infolist():
                    pure = PurePosixPath(info.filename)
                    if pure.is_absolute() or ".." in pure.parts:
                        raise TranslationError(f"翻译包包含不安全路径：{info.filename}")
                    relative = "/".join(pure.parts[1:]) if len(pure.parts) > 1 else ""
                    if relative not in allowed_suffixes:
                        continue
                    target = staging.joinpath(*PurePosixPath(relative).parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(info) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    matched.add(relative)
            required = {"sentencepiece.model", "model/config.json", "model/model.bin"}
            if not required <= matched:
                raise TranslationError("翻译包缺少 CTranslate2 模型或 sentencepiece 分词器")
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
            staging.replace(self.cache_dir)
            return self.cache_dir
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def download_and_install(
        self,
        progress: Callable[[int, int, str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> Path:
        progress = progress or (lambda _current, _total, _message: None)
        cancelled = cancelled or (lambda: False)
        if self.model_available:
            progress(TRANSLATION_PACKAGE_SIZE, TRANSLATION_PACKAGE_SIZE, "本地中文翻译组件已安装")
            return self.cache_dir
        package_dir = self.cache_dir.parent / "packages"
        package_dir.mkdir(parents=True, exist_ok=True)
        package = package_dir / TRANSLATION_PACKAGE_NAME
        if package.exists():
            try:
                installed = self.install_package(package)
                progress(TRANSLATION_PACKAGE_SIZE, TRANSLATION_PACKAGE_SIZE, "已从本地缓存安装中文翻译组件")
                return installed
            except TranslationError:
                package.unlink()
        partial = package.with_suffix(package.suffix + ".partial")
        start = partial.stat().st_size if partial.exists() else 0
        if start > TRANSLATION_PACKAGE_SIZE:
            partial.unlink(); start = 0
        headers = {"User-Agent": "MaixYoloConverter/0.1 local-translator"}
        while start < TRANSLATION_PACKAGE_SIZE:
            if cancelled():
                raise TranslationError("本地翻译组件下载已取消，断点已保留")
            last_error: Exception | None = None
            for attempt in range(3):
                try:
                    start = partial.stat().st_size if partial.exists() else 0
                    end = min(TRANSLATION_PACKAGE_SIZE - 1, start + 4 * 1024 * 1024 - 1)
                    request_headers = dict(headers); request_headers["Range"] = f"bytes={start}-{end}"
                    request = urllib.request.Request(TRANSLATION_PACKAGE_URL, headers=request_headers)
                    with urllib.request.urlopen(request, timeout=60) as response:
                        status = getattr(response, "status", response.getcode())
                        content_range = response.headers.get("Content-Range", "")
                        if status != 206 or not content_range.startswith(f"bytes {start}-"):
                            raise TranslationError(f"翻译服务器未正确返回断点分片：{content_range or status}")
                        expected = end - start + 1
                        written = 0
                        with partial.open("ab" if start else "wb") as output:
                            while written < expected:
                                if cancelled():
                                    raise TranslationError("本地翻译组件下载已取消，断点已保留")
                                chunk = response.read(min(1024 * 1024, expected - written))
                                if not chunk: break
                                output.write(chunk); written += len(chunk)
                        if written != expected:
                            raise TranslationError(f"翻译包分片不完整：期望 {expected}，实际 {written}")
                    last_error = None; break
                except (OSError, urllib.error.URLError, TranslationError) as exc:
                    last_error = exc
                    if cancelled(): raise TranslationError("本地翻译组件下载已取消，断点已保留") from exc
                    if attempt == 2: raise TranslationError(f"本地翻译组件下载失败：{exc}") from exc
            if last_error is not None: raise last_error
            start = partial.stat().st_size
            progress(start, TRANSLATION_PACKAGE_SIZE, f"正在下载本地中文翻译组件：{start / 1024 / 1024:.1f}MB / {TRANSLATION_PACKAGE_SIZE / 1024 / 1024:.1f}MB")
        partial.replace(package)
        self.install_package(package)
        progress(TRANSLATION_PACKAGE_SIZE, TRANSLATION_PACKAGE_SIZE, "本地中文翻译组件已安装")
        return self.cache_dir

    def translate(self, text: str) -> str:
        if not self.model_available:
            raise TranslationModelRequired(text)
        try:
            import ctranslate2
            import sentencepiece
        except ImportError as exc:
            raise TranslationError("缺少 ctranslate2 或 sentencepiece，请先安装本地翻译依赖") from exc
        if self._translator is None:
            self._translator = ctranslate2.Translator(str(self.cache_dir / "model"), device="cpu")
            self._sentencepiece = sentencepiece.SentencePieceProcessor(
                model_file=str(self.cache_dir / "sentencepiece.model")
            )
        tokens = self._sentencepiece.encode(text, out_type=str)
        result = self._translator.translate_batch([tokens], beam_size=4)[0]
        translated = self._sentencepiece.decode(result.hypotheses[0]).replace("▁", " ")
        return normalize_detection_prompt(translated)


class HybridPromptTranslator:
    def __init__(self, local_backend: LocalCTranslate2Backend | None = None) -> None:
        self.local_backend = local_backend or LocalCTranslate2Backend()

    def translate(self, name: str, description: str = "") -> TranslationResult:
        source = description.strip() or name.strip()
        if not source:
            raise TranslationError("对象名称不能为空")
        prompt = glossary_prompt(name, description)
        if prompt:
            return TranslationResult(prompt, "glossary", source)
        prompt = self.local_backend.translate(source)
        return TranslationResult(prompt, "ctranslate2", source)
