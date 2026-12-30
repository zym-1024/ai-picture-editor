import base64
import io

import httpx
from PIL import Image

from app.config import get_settings
from app.providers.base import (
    EditRequest,
    GenerateRequest,
    ImageProvider,
    ProgressCallback,
    ProviderError,
)

_IMAGE_PATH = "/v1/image_generation"
_MIN_EDGE = 512
_MAX_EDGE = 2048
_MAX_PROMPT = 1500
_MAX_COUNT = 9
_TIMEOUT = 180.0

# 业务错误码：MiniMax 用 HTTP 200 承载失败，真正的错误在 base_resp 里
_ERRORS = {
    1008: "账户余额不足",
    2013: "模型拒绝了本次参数",
    2069: "模型已下线",
}


class MiniMaxImageProvider(ImageProvider):
    """MiniMax 图像模型（image-01）。

    只有一个同步接口 POST {base}/v1/image_generation：
    文生图给 prompt，参考图和改图通过 subject_reference 传原图。
    """

    name = "minimax"

    def __init__(self) -> None:
        settings = get_settings()
        if not settings.model_api_key:
            raise ProviderError("未配置 MODEL_API_KEY")
        base = settings.image_base.rstrip("/")
        if not base:
            raise ProviderError("未配置 MODEL_BASE_URL")
        self._model = settings.text_to_image_model
        self._edit_model = settings.image_edit_model
        self._client = httpx.AsyncClient(
            base_url=base,
            headers={"Authorization": f"Bearer {settings.model_api_key}"},
            timeout=_TIMEOUT,
        )
        # 结果链接另取，不带鉴权头，避免把 key 发给 CDN
        self._fetcher = httpx.AsyncClient(timeout=60.0)

    async def generate(
        self, request: GenerateRequest, on_progress: ProgressCallback | None = None
    ) -> list[bytes]:
        if on_progress:
            await on_progress(20, "提交生成")
        payload = self._payload(
            self._model,
            request.prompt,
            _fit_size(request.width, request.height),
            request.count,
            request.seed,
            request.references,
        )
        if on_progress:
            await on_progress(60, "生成中")
        return await self._collect(payload)

    async def edit(
        self, request: EditRequest, on_progress: ProgressCallback | None = None
    ) -> list[bytes]:
        if on_progress:
            await on_progress(20, "提交编辑")
        payload = self._payload(
            self._edit_model,
            request.prompt,
            _fit_size(request.width, request.height),
            request.count,
            None,
            [request.image],
        )
        if on_progress:
            await on_progress(60, "生成中")
        return await self._collect(payload)

    async def upscale(
        self, image: bytes, scale: int, on_progress: ProgressCallback | None = None
    ) -> bytes:
        source = Image.open(io.BytesIO(image))
        width, height = _fit_size(source.width * scale, source.height * scale)
        results = await self.edit(
            EditRequest(
                prompt="提高清晰度，保持主体、构图和颜色不变，不要添加新元素。",
                image=image,
                width=width,
                height=height,
            ),
            on_progress,
        )
        return results[0]

    def _payload(
        self,
        model: str,
        prompt: str,
        size: tuple[int, int],
        count: int,
        seed: int | None,
        references: list[bytes],
    ) -> dict:
        width, height = size
        payload: dict = {
            "model": model,
            "prompt": prompt[:_MAX_PROMPT],
            "width": width,
            "height": height,
            "response_format": "url",
            "n": max(1, min(count, _MAX_COUNT)),
        }
        if seed is not None:
            payload["seed"] = seed
        # 参考图目前只支持 character 一种类型，且官方建议只传一张
        if references:
            payload["subject_reference"] = [
                {"type": "character", "image_file": _data_url(references[0])}
            ]
        return payload

    async def _collect(self, payload: dict) -> list[bytes]:
        response = await self._client.post(_IMAGE_PATH, json=payload)
        body = _parse(response)
        images: list[bytes] = []
        for item in _items(body):
            if isinstance(item, str):
                images.append(await _download(self._fetcher, item))
                continue
            raw = item.get("b64_json")
            if raw:
                images.append(base64.b64decode(raw))
                continue
            url = item.get("url")
            if url:
                images.append(await _download(self._fetcher, url))
        if not images:
            raise ProviderError("模型服务未返回图片")
        return images


def _items(body: dict) -> list:
    """取出图片列表。

    实测 url 模式返回 {"image_urls": [...]}，base64 模式返回 [{"b64_json": ...}]，
    这里同时兼容数组形态。
    """
    data = body.get("data")
    if isinstance(data, dict):
        return list(data.get("image_urls") or [])
    if isinstance(data, list):
        return list(data)
    return []


def _parse(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError as exc:
        raise ProviderError(f"模型服务返回非 JSON 响应（HTTP {response.status_code}）") from exc

    if response.status_code != httpx.codes.OK:
        raise ProviderError(_describe(body.get("base_resp") or {}, response.status_code))

    base_resp = body.get("base_resp") or {}
    code = base_resp.get("status_code", 0)
    if code:
        raise ProviderError(_describe(base_resp, code))
    return body


def _describe(base_resp: dict, status: int) -> str:
    message = base_resp.get("status_msg") or ""
    suffix = f"：{message}" if message else ""
    known = _ERRORS.get(status)
    if known:
        return f"{known}（{status}）{suffix}"
    return f"模型服务错误（{status}）{suffix}"


async def _download(client: httpx.AsyncClient, url: str) -> bytes:
    """结果链接 24 小时过期，必须立即取回转存到自有存储。"""
    response = await client.get(url)
    if response.status_code != httpx.codes.OK:
        raise ProviderError("生成结果下载失败")
    return response.content


def _data_url(raw: bytes) -> str:
    fmt = "png"
    try:
        fmt = (Image.open(io.BytesIO(raw)).format or "PNG").lower()
    except Exception:
        fmt = "png"
    return f"data:image/{fmt};base64," + base64.b64encode(raw).decode()


def _fit_size(width: int | None, height: int | None) -> tuple[int, int]:
    """MiniMax 要求边长在 [512, 2048] 且是 8 的倍数。"""
    w = int(width or _MIN_EDGE)
    h = int(height or _MIN_EDGE)
    scale = max(_MIN_EDGE / min(w, h), 1)
    w, h = w * scale, h * scale
    long_edge = max(w, h)
    if long_edge > _MAX_EDGE:
        factor = _MAX_EDGE / long_edge
        w, h = w * factor, h * factor
    return _snap(w), _snap(h)


def _snap(value: float) -> int:
    snapped = int(round(value / 8) * 8)
    return max(_MIN_EDGE, min(_MAX_EDGE, snapped))
