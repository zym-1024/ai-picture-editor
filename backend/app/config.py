from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_env: str = "development"
    api_port: int = 7302

    database_url: str = "postgresql+asyncpg://retouch:retouch_dev@localhost:7311/retouch"
    redis_url: str = "redis://localhost:7312"

    s3_endpoint: str = "http://localhost:7313"
    # 浏览器打开签名 URL 的地址；空则与 s3_endpoint 相同
    s3_public_endpoint: str = ""
    s3_access_key: str = "retouch"
    s3_secret_key: str = "retouch_dev"
    s3_bucket: str = "retouch"
    # 签名 URL 有效期，秒
    s3_url_ttl: int = 900

    # HS256 要求密钥不短于 32 字节
    jwt_secret: str = "dev-only-secret-please-change-in-production"
    jwt_ttl_hours: int = 24

    # image provider: mock | dashscope | minimax
    image_provider: str = "mock"
    # 模型服务凭据：规划模型与图像模型共用一把 key；旧变量名仍然兼容
    model_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("MODEL_API_KEY", "DASHSCOPE_API_KEY"),
    )
    # 规划模型根地址：OpenAI 兼容模式，必须带 /v1，代码不再拼接路径
    # MiniMax：https://api.minimax.cn/v1
    # 百炼：https://dashscope.aliyuncs.com/compatible-mode/v1
    model_base_url: str = Field(
        default="",
        validation_alias=AliasChoices("MODEL_BASE_URL", "DASHSCOPE_BASE_URL"),
    )
    # 图像模型根地址：服务商原生接口，不带版本路径
    # MiniMax：https://api.minimax.cn；百炼：https://dashscope.aliyuncs.com
    image_base_url: str = ""
    text_to_image_model: str = "qwen-image-3.0-pro"
    image_edit_model: str = "qwen-image-edit-max"
    planner_model: str = "qwen-plus"
    # auto：有 rembg 用 rembg，否则四角抠图；测试强制 corner 以免下载模型
    matting_provider: str = "auto"
    # auto：有 rapidocr 则识别文字层；none 跳过；测试强制 none
    ocr_provider: str = "auto"

    @property
    def image_base(self) -> str:
        """图像模型根地址，去掉尾部斜杠。"""
        return self.image_base_url.rstrip("/")

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def frontend_dist(self) -> Path:
        return ROOT_DIR / "frontend" / "dist"


@lru_cache
def get_settings() -> Settings:
    return Settings()
