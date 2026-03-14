from __future__ import annotations

from typing import Any, AsyncGenerator, Callable, Dict, List, Optional
import json

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.logger import get_logger
from app.services.knowledge_base_service import KnowledgeBaseService


logger = get_logger(service="rag")


class RagService:
    def __init__(self, db: AsyncSession, model: Optional[str] = None):
        self.db = db
        self.client = AsyncOpenAI(
            api_key=settings.DEEPSEEK_API_KEY,
            base_url=settings.DEEPSEEK_BASE_URL,
        )
        self.model = model or settings.DEEPSEEK_CHAT_MODEL
        self.kb_service = KnowledgeBaseService(db)

    @staticmethod
    def _extract_question(messages: List[Dict[str, Any]]) -> str:
        if not messages:
            return ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return str(msg.get("content", "")).strip()
        return str(messages[-1].get("content", "")).strip()

    @staticmethod
    def _build_context(chunks: List[Dict[str, Any]]) -> str:
        if not chunks:
            return "未检索到可用知识片段。"
        blocks: List[str] = []
        for i, item in enumerate(chunks, start=1):
            blocks.append(
                f"[{i}] 文件: {item.get('file_name', 'unknown')} | 分块: {item.get('chunk_index', '-')}\n"
                f"内容: {item.get('content', '')}"
            )
        return "\n\n".join(blocks)

    def _build_messages(self, chat_messages: List[Dict[str, Any]], context: str) -> List[Dict[str, str]]:
        system_prompt = (
            "你是知识库问答助手。"
            "请严格基于给定的知识片段回答。"
            "如果知识片段不足以回答，明确说“知识库中没有足够信息”。"
            "回答尽量简洁准确。"
            "\n\n可用知识片段如下：\n"
            f"{context}"
        )

        result: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for msg in chat_messages:
            role = str(msg.get("role", "user"))
            if role not in {"user", "assistant", "system"}:
                continue
            content = str(msg.get("content", ""))
            result.append({"role": role, "content": content})
        return result

    async def generate_stream(
        self,
        *,
        user_id: int,
        conversation_id: int,
        knowledge_base_id: int,
        messages: List[Dict[str, Any]],
        top_k: int = 5,
        on_complete: Optional[Callable[[int, int, List[Dict], str], None]] = None,
    ) -> AsyncGenerator[str, None]:
        question = self._extract_question(messages)
        if not question:
            error_msg = json.dumps("问题为空，无法进行 RAG 问答。", ensure_ascii=False)
            yield f"data: {error_msg}\n\n"
            yield "data: [DONE]\n\n"
            return

        try:
            await self.kb_service.bind_conversation_to_knowledge_base(
                user_id=user_id,
                conversation_id=conversation_id,
                knowledge_base_id=knowledge_base_id,
            )
            chunks = await self.kb_service.retrieve_chunks(
                user_id=user_id,
                knowledge_base_id=knowledge_base_id,
                query=question,
                top_k=top_k,
            )
            rag_messages = self._build_messages(messages, self._build_context(chunks))

            full_response: List[str] = []
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=rag_messages,
                stream=True,
            )

            async for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    delta = chunk.choices[0].delta.content
                    full_response.append(delta)
                    yield f"data: {json.dumps(delta, ensure_ascii=False)}\n\n"

            final_answer = "".join(full_response)
            if on_complete:
                await on_complete(user_id, conversation_id, messages, final_answer)

            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.error("RAG generation failed: {}", exc, exc_info=True)
            error_msg = json.dumps(f"RAG 问答失败: {exc}", ensure_ascii=False)
            yield f"data: {error_msg}\n\n"
            yield "data: [DONE]\n\n"
