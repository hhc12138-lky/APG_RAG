from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import json
import shutil
import uuid

import faiss
import numpy as np
from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logger import get_logger
from app.models.conversation import Conversation
from app.models.conversation_kb_binding import ConversationKnowledgeBaseBinding
from app.models.knowledge_base import KnowledgeBase
from app.models.knowledge_chunk import KnowledgeChunk
from app.models.knowledge_document import KnowledgeDocument
from app.services.embedding_api_service import EmbeddingAPIService


logger = get_logger(service="knowledge_base")


class KnowledgeBaseService:
    MAX_UPLOAD_BYTES = 20 * 1024 * 1024
    ALLOWED_SUFFIXES = {".md", ".txt"}
    DEFAULT_CHUNK_SIZE = 800
    DEFAULT_CHUNK_OVERLAP = 100

    DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
    FILE_ROOT = DATA_ROOT / "kb_files"
    INDEX_ROOT = DATA_ROOT / "kb_indexes"

    def __init__(self, db: AsyncSession):
        self.db = db
        self.embedding_service = EmbeddingAPIService()
        self.FILE_ROOT.mkdir(parents=True, exist_ok=True)
        self.INDEX_ROOT.mkdir(parents=True, exist_ok=True)

    async def _ensure_db(self) -> bool:
        if hasattr(self.db, "ensure_connection"):
            return await self.db.ensure_connection()
        return True

    async def list_knowledge_bases(self, user_id: int) -> List[Dict]:
        if not await self._ensure_db():
            return []

        doc_count_subquery = (
            select(
                KnowledgeDocument.knowledge_base_id.label("kb_id"),
                func.count(KnowledgeDocument.id).label("doc_count"),
            )
            .group_by(KnowledgeDocument.knowledge_base_id)
            .subquery()
        )
        stmt = (
            select(
                KnowledgeBase,
                func.coalesce(doc_count_subquery.c.doc_count, 0),
            )
            .outerjoin(doc_count_subquery, KnowledgeBase.id == doc_count_subquery.c.kb_id)
            .where(KnowledgeBase.user_id == user_id)
            .order_by(KnowledgeBase.created_at.desc())
        )
        result = await self.db.execute(stmt)
        items = result.all()
        return [
            {
                "id": kb.id,
                "name": kb.name,
                "created_at": kb.created_at.isoformat() if kb.created_at else "",
                "updated_at": kb.updated_at.isoformat() if kb.updated_at else "",
                "document_count": int(doc_count or 0),
            }
            for kb, doc_count in items
        ]

    async def create_knowledge_base(self, user_id: int, name: str) -> Dict:
        if not await self._ensure_db():
            raise ValueError("数据库不可用，无法创建知识库。")

        normalized_name = (name or "").strip()
        if not normalized_name:
            raise ValueError("知识库名称不能为空。")
        if len(normalized_name) > 128:
            raise ValueError("知识库名称过长（最多128字符）。")

        exists_stmt = select(KnowledgeBase).where(
            KnowledgeBase.user_id == user_id,
            KnowledgeBase.name == normalized_name,
        )
        existing = (await self.db.execute(exists_stmt)).scalar_one_or_none()
        if existing is not None:
            raise ValueError("同名知识库已存在。")

        kb = KnowledgeBase(user_id=user_id, name=normalized_name)
        self.db.add(kb)
        await self.db.commit()
        await self.db.refresh(kb)

        self._knowledge_base_dir(user_id, kb.id).mkdir(parents=True, exist_ok=True)
        return {
            "id": kb.id,
            "name": kb.name,
            "created_at": kb.created_at.isoformat() if kb.created_at else "",
            "updated_at": kb.updated_at.isoformat() if kb.updated_at else "",
            "document_count": 0,
        }

    async def delete_knowledge_base(self, user_id: int, knowledge_base_id: int) -> None:
        if not await self._ensure_db():
            raise ValueError("数据库不可用，无法删除知识库。")

        kb = await self._get_owned_knowledge_base(user_id, knowledge_base_id)
        if kb is None:
            raise ValueError("知识库不存在。")

        await self.db.delete(kb)
        await self.db.commit()
        self._cleanup_knowledge_base_files(user_id, knowledge_base_id)

    async def list_documents(self, user_id: int, knowledge_base_id: int) -> List[Dict]:
        if not await self._ensure_db():
            return []

        kb = await self._get_owned_knowledge_base(user_id, knowledge_base_id)
        if kb is None:
            raise ValueError("知识库不存在。")

        stmt = (
            select(KnowledgeDocument)
            .where(KnowledgeDocument.knowledge_base_id == knowledge_base_id)
            .order_by(KnowledgeDocument.created_at.desc())
        )
        docs = (await self.db.execute(stmt)).scalars().all()
        return [
            {
                "id": doc.id,
                "knowledge_base_id": doc.knowledge_base_id,
                "file_name": doc.file_name,
                "file_size": doc.file_size,
                "created_at": doc.created_at.isoformat() if doc.created_at else "",
            }
            for doc in docs
        ]

    async def upload_document(
        self,
        user_id: int,
        knowledge_base_id: int,
        file: UploadFile,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> Dict:
        if not await self._ensure_db():
            raise ValueError("数据库不可用，无法上传文档。")

        kb = await self._get_owned_knowledge_base(user_id, knowledge_base_id)
        if kb is None:
            raise ValueError("知识库不存在。")

        if file is None or not file.filename:
            raise ValueError("未接收到文件。")

        suffix = Path(file.filename).suffix.lower()
        if suffix not in self.ALLOWED_SUFFIXES:
            raise ValueError("仅支持上传 .md 与 .txt 文件。")

        file_bytes = await file.read()
        file_size = len(file_bytes)
        if file_size == 0:
            raise ValueError("文件内容为空。")
        if file_size > self.MAX_UPLOAD_BYTES:
            raise ValueError("文件超过 20MB 限制。")

        text = file_bytes.decode("utf-8-sig", errors="ignore").strip()
        if not text:
            raise ValueError("文件解析后为空，请上传 UTF-8 编码的文本文件。")

        chunks = self._split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise ValueError("文档无法切分出有效文本块。")

        embeddings = await self.embedding_service.embed_texts(chunks)
        if len(embeddings) != len(chunks):
            raise ValueError("向量化结果与文本块数量不一致。")

        storage_dir = self._knowledge_base_dir(user_id, knowledge_base_id)
        storage_dir.mkdir(parents=True, exist_ok=True)
        stored_name = f"{uuid.uuid4().hex}{suffix}"
        stored_path = storage_dir / stored_name

        document: Optional[KnowledgeDocument] = None
        try:
            with open(stored_path, "wb") as f:
                f.write(file_bytes)

            document = KnowledgeDocument(
                knowledge_base_id=knowledge_base_id,
                file_name=file.filename,
                stored_path=str(stored_path),
                file_size=file_size,
            )
            self.db.add(document)
            await self.db.flush()

            for idx, (chunk_text, emb) in enumerate(zip(chunks, embeddings)):
                chunk = KnowledgeChunk(
                    knowledge_base_id=knowledge_base_id,
                    document_id=document.id,
                    chunk_index=idx,
                    content=chunk_text,
                    embedding_json=json.dumps(emb, ensure_ascii=False),
                )
                self.db.add(chunk)
            await self.db.flush()

            await self._rebuild_index(knowledge_base_id)
            await self.db.commit()
            await self.db.refresh(document)
        except Exception:
            await self.db.rollback()
            if stored_path.exists():
                try:
                    stored_path.unlink()
                except OSError:
                    pass
            raise

        logger.info(
            "Uploaded document '{}' for user {} kb {} (chunks={})",
            file.filename,
            user_id,
            knowledge_base_id,
            len(chunks),
        )
        return {
            "id": document.id,
            "knowledge_base_id": document.knowledge_base_id,
            "file_name": document.file_name,
            "file_size": document.file_size,
            "created_at": document.created_at.isoformat() if document.created_at else "",
            "chunk_count": len(chunks),
        }

    async def delete_document(self, user_id: int, knowledge_base_id: int, document_id: int) -> None:
        if not await self._ensure_db():
            raise ValueError("数据库不可用，无法删除文档。")

        kb = await self._get_owned_knowledge_base(user_id, knowledge_base_id)
        if kb is None:
            raise ValueError("知识库不存在。")

        stmt = select(KnowledgeDocument).where(
            KnowledgeDocument.id == document_id,
            KnowledgeDocument.knowledge_base_id == knowledge_base_id,
        )
        document = (await self.db.execute(stmt)).scalar_one_or_none()
        if document is None:
            raise ValueError("文档不存在。")

        stored_path = Path(document.stored_path) if document.stored_path else None
        await self.db.delete(document)
        await self.db.flush()
        await self._rebuild_index(knowledge_base_id)
        await self.db.commit()

        if stored_path and stored_path.exists():
            try:
                stored_path.unlink()
            except OSError:
                logger.warning("Failed to remove stored file {}", stored_path)

    async def bind_conversation_to_knowledge_base(
        self,
        user_id: int,
        conversation_id: int,
        knowledge_base_id: int,
    ) -> int:
        if not await self._ensure_db():
            raise ValueError("数据库不可用，无法绑定会话与知识库。")

        conversation = await self._get_owned_conversation(user_id, conversation_id)
        if conversation is None:
            raise ValueError("会话不存在。")

        kb = await self._get_owned_knowledge_base(user_id, knowledge_base_id)
        if kb is None:
            raise ValueError("知识库不存在。")

        binding_stmt = select(ConversationKnowledgeBaseBinding).where(
            ConversationKnowledgeBaseBinding.conversation_id == conversation_id
        )
        binding = (await self.db.execute(binding_stmt)).scalar_one_or_none()
        if binding is None:
            binding = ConversationKnowledgeBaseBinding(
                conversation_id=conversation_id,
                knowledge_base_id=knowledge_base_id,
            )
            self.db.add(binding)
            await self.db.commit()
            return knowledge_base_id

        if binding.knowledge_base_id != knowledge_base_id:
            raise ValueError("当前会话已绑定其他知识库，请新建会话后再切换知识库。")
        return binding.knowledge_base_id

    async def retrieve_chunks(
        self,
        user_id: int,
        knowledge_base_id: int,
        query: str,
        top_k: int = 5,
    ) -> List[Dict]:
        if not await self._ensure_db():
            return []
        if not query.strip():
            return []

        kb = await self._get_owned_knowledge_base(user_id, knowledge_base_id)
        if kb is None:
            raise ValueError("知识库不存在。")

        index, chunk_ids = self._load_index(knowledge_base_id)
        if index is None or not chunk_ids:
            return []

        qvec_list = await self.embedding_service.embed_texts([query])
        if not qvec_list:
            return []

        qvec = np.array([qvec_list[0]], dtype=np.float32)
        faiss.normalize_L2(qvec)

        search_top_k = max(1, min(int(top_k), len(chunk_ids)))
        distances, indices = index.search(qvec, search_top_k)
        ranked_pairs: List[Tuple[int, float]] = []
        for idx, score in zip(indices[0].tolist(), distances[0].tolist()):
            if idx < 0 or idx >= len(chunk_ids):
                continue
            ranked_pairs.append((chunk_ids[idx], float(score)))
        if not ranked_pairs:
            return []

        rank_chunk_ids = [chunk_id for chunk_id, _ in ranked_pairs]
        score_map = {chunk_id: score for chunk_id, score in ranked_pairs}

        stmt = (
            select(KnowledgeChunk, KnowledgeDocument.file_name)
            .join(KnowledgeDocument, KnowledgeChunk.document_id == KnowledgeDocument.id)
            .where(KnowledgeChunk.id.in_(rank_chunk_ids))
        )
        rows = (await self.db.execute(stmt)).all()
        chunk_map = {chunk.id: (chunk, file_name) for chunk, file_name in rows}

        ordered_results: List[Dict] = []
        for chunk_id in rank_chunk_ids:
            row = chunk_map.get(chunk_id)
            if row is None:
                continue
            chunk, file_name = row
            ordered_results.append(
                {
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "file_name": file_name,
                    "content": chunk.content,
                    "score": score_map.get(chunk.id, 0.0),
                }
            )
        return ordered_results

    async def _get_owned_knowledge_base(self, user_id: int, knowledge_base_id: int) -> Optional[KnowledgeBase]:
        stmt = select(KnowledgeBase).where(
            KnowledgeBase.id == knowledge_base_id,
            KnowledgeBase.user_id == user_id,
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    async def _get_owned_conversation(self, user_id: int, conversation_id: int) -> Optional[Conversation]:
        stmt = select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
        return (await self.db.execute(stmt)).scalar_one_or_none()

    @classmethod
    def _split_text(cls, text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        normalized_text = " ".join(text.split())
        if not normalized_text:
            return []

        size = max(100, int(chunk_size))
        overlap = max(0, min(int(chunk_overlap), size // 2))

        chunks: List[str] = []
        start = 0
        text_len = len(normalized_text)
        while start < text_len:
            end = min(start + size, text_len)
            piece = normalized_text[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= text_len:
                break
            start = max(0, end - overlap)
        return chunks

    async def _rebuild_index(self, knowledge_base_id: int) -> None:
        stmt = (
            select(KnowledgeChunk.id, KnowledgeChunk.embedding_json)
            .where(KnowledgeChunk.knowledge_base_id == knowledge_base_id)
            .order_by(KnowledgeChunk.id.asc())
        )
        rows = (await self.db.execute(stmt)).all()
        if not rows:
            self._remove_index_files(knowledge_base_id)
            return

        chunk_ids: List[int] = []
        vectors: List[List[float]] = []
        for chunk_id, embedding_json in rows:
            try:
                emb = json.loads(embedding_json)
                if isinstance(emb, Sequence):
                    vectors.append([float(v) for v in emb])
                    chunk_ids.append(int(chunk_id))
            except Exception:
                logger.warning("Skip invalid embedding for chunk {}", chunk_id)

        if not vectors or not chunk_ids:
            self._remove_index_files(knowledge_base_id)
            return

        matrix = np.array(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] == 0:
            self._remove_index_files(knowledge_base_id)
            return

        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)

        index_path, meta_path = self._index_paths(knowledge_base_id)
        faiss.write_index(index, str(index_path))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "chunk_ids": chunk_ids,
                    "dimension": int(matrix.shape[1]),
                },
                f,
                ensure_ascii=False,
            )

    def _load_index(self, knowledge_base_id: int) -> Tuple[Optional[faiss.Index], List[int]]:
        index_path, meta_path = self._index_paths(knowledge_base_id)
        if not index_path.exists() or not meta_path.exists():
            return None, []

        try:
            index = faiss.read_index(str(index_path))
            with open(meta_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            chunk_ids = [int(item) for item in payload.get("chunk_ids", [])]
            return index, chunk_ids
        except Exception as exc:
            logger.error("Failed to load index for kb {}: {}", knowledge_base_id, exc)
            return None, []

    @classmethod
    def _index_paths(cls, knowledge_base_id: int) -> Tuple[Path, Path]:
        index_path = cls.INDEX_ROOT / f"kb_{knowledge_base_id}.faiss"
        meta_path = cls.INDEX_ROOT / f"kb_{knowledge_base_id}_meta.json"
        return index_path, meta_path

    @classmethod
    def _remove_index_files(cls, knowledge_base_id: int) -> None:
        index_path, meta_path = cls._index_paths(knowledge_base_id)
        for path in (index_path, meta_path):
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    logger.warning("Failed to remove index file {}", path)

    @classmethod
    def _knowledge_base_dir(cls, user_id: int, knowledge_base_id: int) -> Path:
        return cls.FILE_ROOT / f"user_{user_id}" / f"kb_{knowledge_base_id}"

    def _cleanup_knowledge_base_files(self, user_id: int, knowledge_base_id: int) -> None:
        kb_dir = self._knowledge_base_dir(user_id, knowledge_base_id)
        if kb_dir.exists():
            shutil.rmtree(kb_dir, ignore_errors=True)
        self._remove_index_files(knowledge_base_id)
