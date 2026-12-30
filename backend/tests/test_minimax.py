import base64
import json

import httpx
import pytest

from app.agent.llm import planner
from app.config import get_settings
from app.providers.base import EditRequest, GenerateRequest, ProviderError
from app.providers.minimax import MiniMaxImageProvider, _fit_size

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
RESULT_URL = "https://cdn.example/out.png"


def _provider(monkeypatch, handler) -> MiniMaxImageProvider:
    settings = get_settings()
    monkeypatch.setattr(settings, "model_api_key", "test-key")
    monkeypatch.setattr(settings, "model_base_url", "https://api.minimax.cn/v1")
    monkeypatch.setattr(settings, "image_base_url", "https://api.minimax.cn")
    monkeypatch.setattr(settings, "text_to_image_model", "image-01")
    monkeypatch.setattr(settings, "image_edit_model", "image-01")
    provider = MiniMaxImageProvider()
    provider._client = httpx.AsyncClient(
        base_url="https://api.minimax.cn", transport=httpx.MockTransport(handler)
    )
    provider._fetcher = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return provider


def _ok(data=None):
    """url 模式的真实形态是 {"image_urls": [...]}。"""
    items = {"image_urls": [RESULT_URL]} if data is None else data
    return httpx.Response(
        200,
        json={
            "id": "x",
            "data": items,
            "metadata": {"success_count": "1", "failed_count": "0"},
            "base_resp": {"status_code": 0, "status_msg": "success"},
        },
    )


def _cdn(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, content=PNG)


async def test_generate_posts_minimax_contract(monkeypatch):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/image_generation":
            return _cdn(request)
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return _ok()

    provider = _provider(monkeypatch, handler)
    request = GenerateRequest(prompt="一只猫", width=1080, height=1350, count=2)
    images = await provider.generate(request)

    assert images == [PNG]
    assert seen["path"] == "/v1/image_generation"
    assert seen["body"]["model"] == "image-01"
    assert seen["body"]["width"] == 1080
    assert seen["body"]["height"] == 1352
    assert seen["body"]["n"] == 2
    assert seen["body"]["response_format"] == "url"
    assert "aspect_ratio" not in seen["body"]


async def test_reference_image_is_sent_as_subject_reference(monkeypatch):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/image_generation":
            return _cdn(request)
        seen["body"] = json.loads(request.content)
        return _ok()

    provider = _provider(monkeypatch, handler)
    request = GenerateRequest(prompt="改成夜景", width=1024, height=1024, references=[PNG])
    await provider.generate(request)

    reference = seen["body"]["subject_reference"][0]
    assert reference["type"] == "character"
    assert reference["image_file"].startswith("data:image/png;base64,")


async def test_edit_sends_source_image_and_target_size(monkeypatch):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/image_generation":
            return _cdn(request)
        seen["body"] = json.loads(request.content)
        return _ok()

    provider = _provider(monkeypatch, handler)
    request = EditRequest(prompt="换成海边", image=PNG, width=1024, height=1024)
    await provider.edit(request)

    assert seen["body"]["subject_reference"][0]["type"] == "character"
    assert seen["body"]["width"] == 1024
    assert seen["body"]["height"] == 1024


async def test_base64_result_is_decoded(monkeypatch):
    encoded = base64.b64encode(PNG).decode()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/image_generation":
            return _cdn(request)
        return httpx.Response(
            200,
            json={
                "id": "x",
                "data": [{"b64_json": encoded}],
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    provider = _provider(monkeypatch, handler)
    request = GenerateRequest(prompt="一只猫", width=1024, height=1024)

    assert await provider.generate(request) == [PNG]


async def test_business_error_comes_from_base_resp(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "",
                "data": None,
                "base_resp": {"status_code": 1008, "status_msg": "insufficient balance"},
            },
        )

    provider = _provider(monkeypatch, handler)
    request = GenerateRequest(prompt="一只猫", width=1024, height=1024)

    with pytest.raises(ProviderError, match="余额不足"):
        await provider.generate(request)


async def test_http_error_is_reported(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="404 page not found")

    provider = _provider(monkeypatch, handler)
    request = GenerateRequest(prompt="一只猫", width=1024, height=1024)

    with pytest.raises(ProviderError, match="404"):
        await provider.generate(request)


async def test_result_url_is_downloaded(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/v1/image_generation":
            return _cdn(request)
        return _ok()

    provider = _provider(monkeypatch, handler)
    request = GenerateRequest(prompt="一只猫", width=1024, height=1024)

    images = await provider.generate(request)

    assert images == [PNG]


def test_planner_base_url_is_used_verbatim(monkeypatch):
    """规划模型地址必须整体来自配置，代码不再拼接路径。"""
    settings = get_settings()
    monkeypatch.setattr(settings, "model_api_key", "test-key")
    monkeypatch.setattr(settings, "model_base_url", "https://api.minimax.cn/v1")
    planner.cache_clear()
    try:
        assert planner().openai_api_base == "https://api.minimax.cn/v1"
    finally:
        planner.cache_clear()


def test_fit_size_snaps_to_multiple_of_eight():
    assert _fit_size(1080, 1350) == (1080, 1352)
    assert _fit_size(1920, 1080) == (1920, 1080)

    width, height = _fit_size(426, 240)
    assert min(width, height) >= 512
    assert max(width, height) <= 2048
    assert width % 8 == 0
    assert height % 8 == 0
