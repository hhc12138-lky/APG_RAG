from __future__ import annotations

from typing import Any, Dict, List, Optional

from openai import APIStatusError, AsyncOpenAI, AuthenticationError, NotFoundError, PermissionDeniedError

from app.core.config import settings


class EmbeddingProviderError(RuntimeError):
    pass


class EmbeddingAPIService:
    def __init__(self) -> None:
        self.base_url = settings.EMBEDDING_BASE_URL
        self.client = AsyncOpenAI(
            api_key=settings.EMBEDDING_API_KEY,
            base_url=self.base_url,
        )
        self.model = settings.EMBEDDING_MODEL

    def _resolve_batch_size(self, requested_batch_size: int) -> int:
        size = max(1, int(requested_batch_size))
        base = (self.base_url or "").lower()
        model = (self.model or "").lower()
        # DashScope text-embedding-v4: batch size must be <= 10.
        if "dashscope.aliyuncs.com" in base or model == "text-embedding-v4":
            return min(size, 10)
        return size

    @staticmethod
    def _extract_api_error_message(exc: APIStatusError) -> Optional[str]:
        response = getattr(exc, "response", None)
        if response is None:
            return None

        try:
            payload: Dict[str, Any] = response.json()
            if isinstance(payload, dict):
                error = payload.get("error")
                if isinstance(error, dict):
                    message = error.get("message")
                    if isinstance(message, str) and message.strip():
                        return message.strip()
        except Exception:
            pass

        response_text = getattr(response, "text", "")
        if isinstance(response_text, str) and response_text.strip():
            return response_text.strip()[:500]
        return None

    async def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []
        if not self.model:
            raise ValueError("EMBEDDING_MODEL 未配置，无法进行向量化。")

        effective_batch_size = self._resolve_batch_size(batch_size)
        vectors: List[List[float]] = []
        for start in range(0, len(texts), effective_batch_size):
            batch = texts[start : start + effective_batch_size]
            try:
                response = await self.client.embeddings.create(model=self.model, input=batch)
            except NotFoundError as exc:
                raise EmbeddingProviderError(
                    "嵌入模型或端点不存在，请检查 llm_backend/.env 中 EMBEDDING_MODEL 与 EMBEDDING_BASE_URL。"
                ) from exc
            except (AuthenticationError, PermissionDeniedError) as exc:
                raise EmbeddingProviderError(
                    "嵌入服务鉴权失败，请检查 llm_backend/.env 中 EMBEDDING_API_KEY 是否正确且有权限。"
                ) from exc
            except APIStatusError as exc:
                status_code = getattr(exc, "status_code", "unknown")
                provider_message = self._extract_api_error_message(exc)
                if provider_message:
                    raise EmbeddingProviderError(
                        f"嵌入服务调用失败（HTTP {status_code}）：{provider_message}"
                    ) from exc
                raise EmbeddingProviderError(
                    f"嵌入服务调用失败（HTTP {status_code}），请检查服务可用性与模型配置。"
                ) from exc
            sorted_data = sorted(response.data, key=lambda item: item.index)
            vectors.extend([item.embedding for item in sorted_data])
        return vectors
