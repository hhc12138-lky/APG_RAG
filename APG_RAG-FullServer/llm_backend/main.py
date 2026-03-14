from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Dict, List, Optional
import asyncio
import hashlib
import os

from app.api import api_router
from app.core.config import settings
from app.core.database import AsyncSessionLocal, Base, engine, get_db
from app.core.hashing import get_password_hash
from app.core.logger import get_logger, log_structured
from app.core.middleware import LoggingMiddleware
from app.core.security import get_current_user
from app.models import (
    Conversation,
    ConversationKnowledgeBaseBinding,
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeDocument,
    Message,
    User,
)
from app.services.conversation_service import ConversationService
from app.services.embedding_api_service import EmbeddingProviderError
from app.services.knowledge_base_service import KnowledgeBaseService
from app.services.llm_factory import LLMFactory
from app.services.rag_service import RagService


logger = get_logger(service="main")

app = FastAPI(title="AssistGen REST API")
app.add_middleware(LoggingMiddleware)

cors_origins_env = os.getenv("CORS_ALLOW_ORIGINS", "")
cors_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
if not cors_origins:
    cors_origins = [
        "http://localhost:5505",
        "http://127.0.0.1:5505",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")


def _log_backend_ready() -> None:
    logger.info("BACKEND_READY: 后端服务已完成初始化，可以启动前端。")
    logger.info("建议前端启动命令: cd ../frontend && npm run dev")


def _is_truthy(value: Optional[str]) -> bool:
    if value is None:
        return False
    normalized = value.strip().lower()
    return normalized in {"1", "true", "yes", "on"}


async def _prewarm_apg_service() -> None:
    should_prewarm = _is_truthy(os.getenv("APG_PREWARM", "true"))
    if not should_prewarm:
        logger.info("APG prewarm is disabled by APG_PREWARM env.")
        return
    try:
        logger.info("APG prewarm started...")
        start = asyncio.get_running_loop().time()
        await asyncio.to_thread(LLMFactory.create_apg_service)
        elapsed = asyncio.get_running_loop().time() - start
        logger.info("APG prewarm finished in {:.2f}s.", elapsed)
    except Exception as exc:
        logger.warning("APG prewarm failed: {}", exc, exc_info=True)


@app.on_event("startup")
async def startup_init_db():
    database_url = settings.get_database_url()
    try:
        if database_url.startswith("sqlite"):
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            async with AsyncSessionLocal() as db:
                if hasattr(db, "ensure_connection") and not await db.ensure_connection():
                    logger.warning("SQL 服务不可用，跳过初始化默认用户")
                    return
                result = await db.execute(select(User).where(User.email == "admin"))
                existing = result.scalar_one_or_none()
                if existing is None:
                    raw_password = "123456"
                    hashed = hashlib.sha256(raw_password.encode("utf-8")).hexdigest()
                    admin_user = User(
                        username="admin",
                        email="admin",
                        password_hash=get_password_hash(hashed),
                        status="active",
                    )
                    db.add(admin_user)
                    await db.commit()
                    logger.info("已创建默认管理员账户 admin/123456")
    except Exception as exc:
        logger.warning(f"初始化 SQLite 数据库失败: {str(exc)}")
    finally:
        await _prewarm_apg_service()
        _log_backend_ready()


def _check_user_match(request_user_id: Optional[int], current_user_id: int) -> None:
    if request_user_id is not None and int(request_user_id) != int(current_user_id):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="用户身份不匹配。")


class ApgRequest(BaseModel):
    messages: List[Dict[str, str]]
    user_id: Optional[int] = None
    conversation_id: Optional[int] = None


class ChatMessage(BaseModel):
    messages: List[Dict[str, str]]
    user_id: Optional[int] = None
    conversation_id: int


class RagChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    user_id: Optional[int] = None
    conversation_id: int
    knowledge_base_id: int
    top_k: int = 5


class CreateConversationRequest(BaseModel):
    user_id: Optional[int] = None
    dialogue_type: Optional[str] = None
    knowledge_base_id: Optional[int] = None


class UpdateConversationNameRequest(BaseModel):
    name: str


class CreateKnowledgeBaseRequest(BaseModel):
    name: str


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/api/chat")
async def chat_endpoint(
    request: ChatMessage,
    current_user: User = Depends(get_current_user),
):
    try:
        _check_user_match(request.user_id, current_user.id)
        logger.info(
            "Processing chat request for user {} in conversation {}",
            current_user.id,
            request.conversation_id,
        )
        chat_service = LLMFactory.create_chat_service()
        return StreamingResponse(
            chat_service.generate_stream(
                messages=request.messages,
                user_id=current_user.id,
                conversation_id=request.conversation_id,
                on_complete=ConversationService.save_message,
            ),
            media_type="text/event-stream",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Chat error: {str(exc)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/apg")
async def apg_endpoint(
    request: ApgRequest,
    current_user: User = Depends(get_current_user),
):
    try:
        _check_user_match(request.user_id, current_user.id)
        message_count = len(request.messages or [])
        last_message = ""
        if request.messages:
            last_message = str(request.messages[-1].get("content", ""))

        logger.info(
            "Processing APG request for user {} (messages={}, last_message_len={})",
            current_user.id,
            message_count,
            len(last_message),
        )

        apg_service = LLMFactory.create_apg_service()
        log_structured(
            "apg_request",
            {
                "user_id": current_user.id,
                "message_count": message_count,
                "last_message": (last_message[:100] + "...") if last_message else "",
            },
        )

        return StreamingResponse(
            apg_service.generate_stream(
                request.messages,
                user_id=current_user.id,
                conversation_id=request.conversation_id,
            ),
            media_type="text/event-stream",
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"APG error for user {current_user.id}: {str(exc)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/rag/chat")
async def rag_chat_endpoint(
    request: RagChatRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        _check_user_match(request.user_id, current_user.id)
        rag_service = RagService(db)
        return StreamingResponse(
            rag_service.generate_stream(
                user_id=current_user.id,
                conversation_id=request.conversation_id,
                knowledge_base_id=request.knowledge_base_id,
                messages=request.messages,
                top_k=request.top_k or 5,
                on_complete=ConversationService.save_message,
            ),
            media_type="text/event-stream",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("RAG chat failed: {}", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/conversations")
async def create_conversation(
    request: CreateConversationRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        _check_user_match(request.user_id, current_user.id)
        dialogue_type = ConversationService.normalize_dialogue_type(request.dialogue_type)
        conversation_id = await ConversationService.create_conversation(
            current_user.id,
            dialogue_type=dialogue_type,
        )
        if request.knowledge_base_id is not None:
            kb_service = KnowledgeBaseService(db)
            await kb_service.bind_conversation_to_knowledge_base(
                user_id=current_user.id,
                conversation_id=conversation_id,
                knowledge_base_id=request.knowledge_base_id,
            )
        return {"conversation_id": conversation_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Error creating conversation: {str(exc)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/conversations/user/{user_id}")
async def get_user_conversations(
    user_id: int,
    current_user: User = Depends(get_current_user),
):
    try:
        _check_user_match(user_id, current_user.id)
        conversations = await ConversationService.get_user_conversations(current_user.id)
        return conversations
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Error getting conversations: {str(exc)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: int,
    user_id: Optional[int] = None,
    current_user: User = Depends(get_current_user),
):
    try:
        _check_user_match(user_id, current_user.id)
        messages = await ConversationService.get_conversation_messages(conversation_id, current_user.id)
        return messages
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Error getting messages: {str(exc)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: int,
    user_id: Optional[int] = None,
    current_user: User = Depends(get_current_user),
):
    try:
        _check_user_match(user_id, current_user.id)
        conversation_service = ConversationService()
        await conversation_service.delete_conversation(conversation_id, current_user.id)
        return {"message": "会话已删除"}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"删除会话失败: {str(exc)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.put("/api/conversations/{conversation_id}/name")
async def update_conversation_name(
    conversation_id: int,
    request: UpdateConversationNameRequest,
    current_user: User = Depends(get_current_user),
):
    try:
        conversation_service = ConversationService()
        await conversation_service.update_conversation_name(
            conversation_id,
            request.name,
            current_user.id,
        )
        return {"message": "会话名称已更新"}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error(f"更新会话名称失败: {str(exc)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/kb")
async def list_knowledge_bases(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        service = KnowledgeBaseService(db)
        return await service.list_knowledge_bases(current_user.id)
    except Exception as exc:
        logger.error("Failed to list knowledge bases: {}", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/kb")
async def create_knowledge_base(
    request: CreateKnowledgeBaseRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        service = KnowledgeBaseService(db)
        return await service.create_knowledge_base(current_user.id, request.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("Failed to create knowledge base: {}", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/api/kb/{knowledge_base_id}")
async def delete_knowledge_base(
    knowledge_base_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        service = KnowledgeBaseService(db)
        await service.delete_knowledge_base(current_user.id, knowledge_base_id)
        return {"message": "知识库已删除"}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Failed to delete knowledge base: {}", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/kb/{knowledge_base_id}/documents")
async def list_knowledge_base_documents(
    knowledge_base_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        service = KnowledgeBaseService(db)
        return await service.list_documents(current_user.id, knowledge_base_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Failed to list kb documents: {}", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/kb/{knowledge_base_id}/documents")
async def upload_knowledge_base_document(
    knowledge_base_id: int,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        service = KnowledgeBaseService(db)
        return await service.upload_document(current_user.id, knowledge_base_id, file)
    except EmbeddingProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.error("Failed to upload kb document: {}", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/api/kb/{knowledge_base_id}/documents/{document_id}")
async def delete_knowledge_base_document(
    knowledge_base_id: int,
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        service = KnowledgeBaseService(db)
        await service.delete_document(current_user.id, knowledge_base_id, document_id)
        return {"message": "文档已删除"}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        logger.error("Failed to delete kb document: {}", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))
