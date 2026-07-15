from __future__ import annotations

import base64
import io
import json
import mimetypes
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .models import ClassSpec, ImageRecord, ReviewFinding


def _data_url(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    raw = path.read_bytes()
    try:
        from PIL import Image
        with Image.open(path) as image:
            if max(image.size) > 1600:
                image.thumbnail((1600, 1600))
                buffer = io.BytesIO()
                image.convert("RGB").save(buffer, format="JPEG", quality=88)
                raw, mime = buffer.getvalue(), "image/jpeg"
    except Exception:
        pass
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _json_content(content: Any) -> dict[str, Any]:
    if isinstance(content, list):
        content = "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    if not isinstance(content, str):
        raise ValueError("视觉 API 未返回文本内容")
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1])
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:].lstrip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("视觉 API 返回值必须是 JSON 对象")
    return value


class OpenAICompatibleVisionBackend:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        timeout: int = 60,
        max_retries: int = 2,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.cancel_check = cancel_check or (lambda: False)

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return self.base_url + "/chat/completions"
        return self.base_url + "/v1/chat/completions"

    def _request(self, content: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.base_url or not self.model or not self.api_key:
            raise ValueError("视觉 API 地址、模型和密钥不能为空")
        payload = json.dumps({
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "user", "content": content}],
        }, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint, data=payload, method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
        )
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if self.cancel_check():
                raise RuntimeError("视觉 API 任务已取消")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = json.loads(response.read().decode("utf-8"))
                return _json_content(body["choices"][0]["message"]["content"])
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(min(2 ** attempt, 4))
        raise RuntimeError(f"视觉 API 调用失败：{last_error}") from last_error

    def suggest_classes(self, image_paths: Sequence[Path]) -> list[dict[str, str]]:
        content: list[dict[str, Any]] = [{
            "type": "text",
            "text": (
                "分析这些训练图片，建议适合目标检测的稳定类别。合并同义词，不要使用过细类别。"
                "只返回 JSON：{\"format_version\":1,\"suggestions\":["
                "{\"name\":\"输出类别名\",\"prompt\":\"英文检测提示词\",\"reason\":\"理由\"}]}"
            ),
        }]
        content.extend({"type": "image_url", "image_url": {"url": _data_url(path)}} for path in image_paths)
        data = self._request(content)
        if int(data.get("format_version") or 0) != 1 or not isinstance(data.get("suggestions"), list):
            raise ValueError("视觉 API 类别建议格式不兼容")
        result: list[dict[str, str]] = []
        for item in data["suggestions"]:
            if isinstance(item, dict) and str(item.get("name", "")).strip() and str(item.get("prompt", "")).strip():
                result.append({key: str(item.get(key, "")).strip() for key in ("name", "prompt", "reason")})
        return result

    def review_image(
        self, image_path: Path, record: ImageRecord, classes: Sequence[ClassSpec]
    ) -> list[ReviewFinding]:
        names = {item.class_id: item.name for item in classes}
        boxes = [
            {"index": index, "class": names.get(item.class_id, item.class_id), "box_xyxy": list(item.box), "confidence": item.confidence}
            for index, item in enumerate(record.detections)
        ]
        content = [
            {
                "type": "text",
                "text": (
                    "复核目标检测标注，指出明显误标、漏标或类别混淆，但不要修改坐标。"
                    f"图片尺寸={record.width}x{record.height}，当前标注={json.dumps(boxes, ensure_ascii=False)}。"
                    "只返回 JSON：{\"format_version\":1,\"findings\":["
                    "{\"code\":\"possible_miss|wrong_class|bad_box|other\",\"message\":\"说明\","
                    "\"severity\":\"info|warning|error\",\"detection_index\":null}]}"
                ),
            },
            {"type": "image_url", "image_url": {"url": _data_url(image_path)}},
        ]
        data = self._request(content)
        if int(data.get("format_version") or 0) != 1 or not isinstance(data.get("findings"), list):
            raise ValueError("视觉 API 复核格式不兼容")
        findings: list[ReviewFinding] = []
        for item in data["findings"]:
            if not isinstance(item, dict) or not str(item.get("message", "")).strip():
                continue
            severity = str(item.get("severity", "warning"))
            if severity not in {"info", "warning", "error"}:
                severity = "warning"
            index = item.get("detection_index")
            findings.append(ReviewFinding(
                code=str(item.get("code", "other")), message=str(item["message"]).strip(),
                severity=severity, detection_index=int(index) if isinstance(index, int) else None,
                provider=self.model,
            ))
        return findings
