from __future__ import annotations

from typing import List, Dict, AsyncGenerator, Callable, Optional, Any
from pathlib import Path
import asyncio
import json
import os
import sys
import time

from dotenv import dotenv_values

from app.core.config import settings
from app.core.logger import get_logger


logger = get_logger(service="apg")


def _ensure_repo_root_on_path() -> None:
    # app/services -> app -> llm_backend -> APG_RAG-FullServer -> APG_RAG
    repo_root = Path(__file__).resolve().parents[4]
    if str(repo_root) not in sys.path:
        sys.path.append(str(repo_root))


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    value = str(value).strip().strip("\"'").lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    return default


def _normalize_env_value(value: Optional[Any]) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).replace("\r", "").strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


class ApgService:
    _pipeline = None
    _lock: Optional[asyncio.Semaphore] = None
    _max_concurrency: Optional[int] = None
    _apg_env: Optional[Dict[str, str]] = None
    _apg_env_path: Optional[Path] = None

    def __init__(self) -> None:
        init_start = time.time()
        logger.info("ApgService init started.")
        _ensure_repo_root_on_path()
        if ApgService._apg_env is None:
            logger.info("ApgService loading APG env config...")
            ApgService._apg_env, ApgService._apg_env_path = self._load_apg_env()
        else:
            logger.info("ApgService reusing cached APG env config.")
        if ApgService._pipeline is None:
            pipeline_start = time.time()
            logger.info("ApgService building APG pipeline...")
            ApgService._pipeline = self._build_pipeline()
            logger.info(
                "ApgService APG pipeline build finished in {:.2f}s.",
                time.time() - pipeline_start,
            )
        else:
            logger.info("ApgService reusing cached APG pipeline.")
        if ApgService._lock is None:
            max_concurrency = self._get_apg_int("APG_MAX_CONCURRENCY", 1)
            if max_concurrency < 1:
                logger.warning(
                    "Invalid APG_MAX_CONCURRENCY={}, fallback to 1.", max_concurrency
                )
                max_concurrency = 1
            ApgService._lock = asyncio.Semaphore(max_concurrency)
            ApgService._max_concurrency = max_concurrency
            logger.info(
                "ApgService created async semaphore (max_concurrency={}).",
                max_concurrency,
            )
        self.pipeline = ApgService._pipeline
        self.lock = ApgService._lock
        self.max_concurrency = ApgService._max_concurrency or 1
        logger.info("ApgService init finished in {:.2f}s.", time.time() - init_start)

    @staticmethod
    def _load_apg_env() -> tuple[Dict[str, str], Optional[Path]]:
        env_file_override = _normalize_env_value(os.getenv("APG_ENV_FILE"))
        if env_file_override:
            env_path = Path(env_file_override)
        else:
            env_path = Path(__file__).resolve().parents[2] / "apgenv.env"

        if not env_path.exists():
            logger.warning("APG env file not found at {}; falling back to defaults.", env_path)
            return {}, None

        raw_values = dotenv_values(env_path)
        parsed: Dict[str, str] = {}
        for key, value in raw_values.items():
            if not key:
                continue
            normalized = _normalize_env_value(value)
            if normalized is not None:
                parsed[key] = normalized

        logger.info("Loaded APG env config from {} ({} keys).", env_path, len(parsed))
        return parsed, env_path

    def _get_apg_env(self, key: str, default: Optional[Any] = None) -> Optional[str]:
        value = None
        if ApgService._apg_env is not None:
            value = ApgService._apg_env.get(key)
        if value in (None, ""):
            value = os.getenv(key)
        if value in (None, ""):
            return _normalize_env_value(default)
        return _normalize_env_value(value)

    def _get_apg_int(self, key: str, default: int) -> int:
        raw = self._get_apg_env(key)
        if raw is None:
            return default
        try:
            return int(raw)
        except (TypeError, ValueError):
            logger.warning("Invalid integer for {}={}, fallback to {}", key, raw, default)
            return default

    def _get_apg_float(self, key: str, default: float) -> float:
        raw = self._get_apg_env(key)
        if raw is None:
            return default
        try:
            return float(raw)
        except (TypeError, ValueError):
            logger.warning("Invalid float for {}={}, fallback to {}", key, raw, default)
            return default

    def _get_apg_bool(self, key: str, default: bool) -> bool:
        return _parse_bool(self._get_apg_env(key), default=default)

    def _build_role_model_env(self) -> Dict[str, Any]:
        base_model = self._get_apg_env("MODEL") or settings.APG_MODEL or settings.DEEPSEEK_CHAT_MODEL
        base_api_key = self._get_apg_env("API_KEY") or settings.DEEPSEEK_API_KEY
        base_base_url = self._get_apg_env("BASE_URL") or settings.DEEPSEEK_BASE_URL

        if not base_model or not base_api_key or not base_base_url:
            raise ValueError(
                "APG base model config is incomplete. Ensure MODEL/API_KEY/BASE_URL exist in apgenv.env."
            )

        def _resolve_model(use_key: str, base_url_key: str, api_key_key: str, model_key: str) -> Dict[str, Any]:
            use_flag = self._get_apg_bool(use_key, default=True)
            model = self._get_apg_env(model_key) or base_model
            api_key = self._get_apg_env(api_key_key) or base_api_key
            base_url = self._get_apg_env(base_url_key) or base_base_url

            if not use_flag:
                model = base_model
                api_key = base_api_key
                base_url = base_base_url

            return {
                use_key: use_flag,
                base_url_key: base_url,
                api_key_key: api_key,
                model_key: model,
            }

        env_config: Dict[str, Any] = {
            "MODEL": base_model,
            "API_KEY": base_api_key,
            "BASE_URL": base_base_url,
        }
        env_config.update(_resolve_model("USE_PLAN_MODEL", "PLAN_BASE_URL", "PLAN_API_KEY", "PLAN_MODEL"))
        env_config.update(
            _resolve_model(
                "USE_REASON_ANSWER",
                "REASON_ANSWER_BASE_URL",
                "REASON_ANSWER_API_KEY",
                "REASON_ANSWER_MODEL",
            )
        )
        env_config.update(
            _resolve_model(
                "USE_REASON_CONCLUDE",
                "REASON_CONCLUDE_BASE_URL",
                "REASON_CONCLUDE_API_KEY",
                "REASON_CONCLUDE_MODEL",
            )
        )
        env_config.update(
            _resolve_model(
                "USE_REFINER_MODEL",
                "REFINER_MODEL_BASE_URL",
                "REFINER_MODEL_API_KEY",
                "REFINER_MODEL_MODEL",
            )
        )
        return env_config

    def _build_pipeline(self):
        build_start = time.time()
        logger.info("APG pipeline build: importing pipeline dependencies...")
        from flashrag.config import Config
        from apg_simple.pipeline.ppl_simple import APGPipeline_Simple
        from apg_simple.utils.flashrag_utils import OpenAI_API_PromptTemplate

        logger.info("APG pipeline build: constructing Config...")
        config = self._build_config(Config)
        logger.info("APG pipeline build: constructing prompt template...")
        prompt_template = OpenAI_API_PromptTemplate(config)

        max_iterations = self._get_apg_int("APG_MAX_ITERATIONS", 8)
        enable_visualizer = self._get_apg_bool("APG_ENABLE_VISUALIZER", False)
        logger.info(
            "APG pipeline build: creating APGPipeline_Simple (max_iterations={}, visualizer={})...",
            max_iterations,
            enable_visualizer,
        )

        pipeline = APGPipeline_Simple(
            config=config,
            prompt_template=prompt_template,
            max_iterations=max_iterations,
            enable_visualizer=enable_visualizer,
        )
        logger.info(
            "APG pipeline build completed in {:.2f}s.",
            time.time() - build_start,
        )
        return pipeline

    def _build_config(self, config_cls):
        retrieval_base_url = self._get_apg_env("APG_RETRIEVAL_BASE_URL")
        retrieval_host = self._get_apg_env("APG_RETRIEVAL_HOST", "127.0.0.1")
        retrieval_port = self._get_apg_int("APG_RETRIEVAL_PORT", 8000)
        if retrieval_base_url:
            api_base_url = retrieval_base_url
        else:
            api_base_url = f"http://{retrieval_host}:{retrieval_port}"

        use_sentence_filter = self._get_apg_bool("APG_USE_SENTENCE_FILTER", False)
        sentence_rerank_url = self._get_apg_env("APG_SENTENCE_RERANK_URL")
        sentence_rerank_timeout = self._get_apg_float("APG_SENTENCE_RERANK_TIMEOUT", 300.0)

        retrieval_topk = self._get_apg_int("APG_RETRIEVAL_TOPK", 5)
        api_timeout = self._get_apg_int("APG_RETRIEVAL_TIMEOUT", 30)
        generator_max_input_len = self._get_apg_int("APG_MAX_INPUT_LEN", 4096)
        generator_batch_size = self._get_apg_int("APG_GENERATOR_BATCH_SIZE", 4)
        max_tokens = self._get_apg_int("APG_MAX_TOKENS", 4096)
        max_iterations = self._get_apg_int("APG_MAX_ITERATIONS", 8)

        env_config = self._build_role_model_env()
        base_model = env_config["MODEL"]
        base_api_key = env_config["API_KEY"]
        base_base_url = env_config["BASE_URL"]

        split_raw = self._get_apg_env("APG_SPLIT", "test") or "test"
        split = [item.strip() for item in split_raw.split(",") if item.strip()] or ["test"]

        config_dict = {
            # basic config (参考 exp.py 的 base_args，保留在线系统必要项)
            "framework": "openai",
            "generator_model": base_model,
            "openai_setting": {
                "api_key": base_api_key,
                "base_url": base_base_url,
            },
            "llm_max_concurrency": self._get_apg_int("APG_LLM_MAX_CONCURRENCY", 0),
            "llm_rate_limit_rpm": self._get_apg_int("APG_LLM_RPM", 0),
            "llm_max_retries": self._get_apg_int("APG_LLM_MAX_RETRIES", 0),
            "llm_retry_backoff": self._get_apg_float("APG_LLM_RETRY_BACKOFF", 1.0),
            "generator_max_input_len": generator_max_input_len,
            "generator_batch_size": generator_batch_size,
            "generation_params": {
                "do_sample": False,
                "max_tokens": max_tokens,
                "temperature": None,
                "top_p": None,
            },
            # retrieval
            "retrieval_method": "api_dense",
            "retrieval_topk": retrieval_topk,
            "instruction": self._get_apg_env("APG_RETRIEVAL_INSTRUCTION", "query: "),
            "retrieval_batch_size": self._get_apg_int("APG_RETRIEVAL_BATCH_SIZE", 16),
            "retrieval_use_fp16": self._get_apg_bool("APG_RETRIEVAL_USE_FP16", True),
            "retrieval_query_max_length": self._get_apg_int("APG_RETRIEVAL_QUERY_MAX_LENGTH", 128),
            "api_base_url": api_base_url,
            "api_host": retrieval_host,
            "api_port": retrieval_port,
            "api_timeout": api_timeout,
            "index_path": "",
            "corpus_path": "",
            "faiss_gpu": False,
            "save_retrieval_cache": self._get_apg_bool("APG_SAVE_RETRIEVAL_CACHE", False),
            "use_retrieval_cache": self._get_apg_bool("APG_USE_RETRIEVAL_CACHE", False),
            "retrieval_cache_path": self._get_apg_env("APG_RETRIEVAL_CACHE_PATH"),
            # sentence filter
            "use_sentence_filter": use_sentence_filter,
            "sentence_reserve_ratio": self._get_apg_float("APG_SENTENCE_RESERVE_RATIO", 0.5),
            "sentence_rank_rho": self._get_apg_float("APG_SENTENCE_RANK_RHO", 0.987),
            "sentence_rank_max_context_words": self._get_apg_int("APG_SENTENCE_RANK_MAX_CONTEXT_WORDS", 100),
            "sentence_rerank_service_url": sentence_rerank_url,
            "sentence_rerank_service_timeout": sentence_rerank_timeout,
            # runtime dirs
            "save_dir": self._get_apg_env("APG_SAVE_DIR", "/tmp/apg_service"),
            "save_note": self._get_apg_env("APG_SAVE_NOTE", "runtime"),
            "data_dir": self._get_apg_env("APG_DATA_DIR", "/tmp"),
            "dataset_name": self._get_apg_env("APG_DATASET_NAME", "runtime"),
            "split": split,
            # 参考 exp.py 的 mode=exp 常用配置；在线单问场景下不依赖数据集采样相关项
            "pipeline_batch_size": self._get_apg_int("APG_PIPELINE_BATCH_SIZE", 10),
            "max_iterations": max_iterations,
            "gpu_id": self._get_apg_env("APG_GPU_ID"),
            # role model config
            "env_config": env_config,
        }

        if use_sentence_filter and not sentence_rerank_url:
            raise ValueError(
                "APG_USE_SENTENCE_FILTER is enabled but APG_SENTENCE_RERANK_URL is not set."
            )

        logger.info(
            "APG config prepared (retrieval_base_url={}, topk={}, timeout={}s, max_iterations={}, sentence_filter={})",
            api_base_url,
            retrieval_topk,
            api_timeout,
            max_iterations,
            use_sentence_filter,
        )

        return config_cls(config_dict=config_dict)

    @staticmethod
    def _extract_question(messages: List[Dict[str, Any]]) -> str:
        if not messages:
            return ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return str(msg.get("content", "")).strip()
        return str(messages[-1].get("content", "")).strip()

    @staticmethod
    async def _stream_text(text: str, delay: float = 0.02) -> AsyncGenerator[str, None]:
        if not text:
            return
        chunks = [text[i : i + 4] for i in range(0, len(text), 4)]
        for chunk in chunks:
            await asyncio.sleep(delay)
            yield chunk

    async def generate_stream(
        self,
        messages: List[Dict],
        user_id: Optional[int] = None,
        conversation_id: Optional[int] = None,
        on_complete: Optional[Callable[[int, int, List[Dict], str], None]] = None,
    ) -> AsyncGenerator[str, None]:
        request_id = f"apg-{int(time.time() * 1000)}"
        seq = 0

        def _sse_event(event: str, payload: Dict[str, Any]) -> str:
            nonlocal seq
            seq += 1
            packet = {
                "request_id": request_id,
                "seq": seq,
                "event": event,
                "payload": payload,
                "ts": int(time.time() * 1000),
            }
            return f"data: {json.dumps(packet, ensure_ascii=False)}\n\n"

        try:
            logger.info(
                "[{}] APG stream started (messages={}, user_id={}, conversation_id={})",
                request_id,
                len(messages or []),
                user_id,
                conversation_id,
            )
            yield _sse_event(
                "apg_started",
                {
                    "user_id": user_id,
                    "conversation_id": conversation_id,
                    "message_count": len(messages or []),
                },
            )

            question = self._extract_question(messages)
            if not question:
                logger.warning("[{}] Empty question received.", request_id)
                yield _sse_event(
                    "apg_error",
                    {
                        "message": "问题为空，无法处理。",
                    },
                )
                yield _sse_event("apg_done", {"status": "error"})
                yield "data: [DONE]\n\n"
                return

            logger.info(
                "[{}] Extracted question (length={}). Waiting for APG lock...",
                request_id,
                len(question),
            )
            start_time = time.time()
            progress_queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()

            async def _progress_callback(snapshot: Dict[str, Any]) -> None:
                await progress_queue.put(snapshot)

            async def _run_pipeline():
                lock_wait_start = time.time()
                async with self.lock:
                    lock_wait_sec = time.time() - lock_wait_start
                    logger.info(
                        "[{}] APG lock acquired after {:.3f}s. Calling pipeline.answer_async...",
                        request_id,
                        lock_wait_sec,
                    )
                    answer, graph_json, recorder, timings = await self.pipeline.answer_async(
                        question,
                        return_details=True,
                        progress_callback=_progress_callback,
                    )
                return answer, graph_json, recorder, timings, lock_wait_sec

            pipeline_task = asyncio.create_task(_run_pipeline())

            while not pipeline_task.done() or not progress_queue.empty():
                try:
                    snapshot = await asyncio.wait_for(progress_queue.get(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                yield _sse_event("apg_iter_graph", snapshot)

            answer, graph_json, recorder, timings, lock_wait_sec = await pipeline_task
            if timings is None:
                timings = {}
            timings["lock_wait_sec"] = round(lock_wait_sec, 3)
            logger.info(
                "[{}] pipeline.answer_async finished (answer_len={}, graph_keys={}, recorder_steps={}).",
                request_id,
                len(answer or ""),
                len(graph_json.keys()) if isinstance(graph_json, dict) else 0,
                len(recorder) if isinstance(recorder, list) else 0,
            )

            logger.info(
                "[{}] APG answered question in {:.2f}s",
                request_id,
                time.time() - start_time,
            )

            sent_any_chunk = False
            async for chunk in self._stream_text(answer):
                if not sent_any_chunk:
                    logger.info("[{}] Sending first response chunk to client.", request_id)
                    sent_any_chunk = True
                yield _sse_event(
                    "apg_answer_chunk",
                    {
                        "text": chunk,
                    },
                )
            yield _sse_event(
                "apg_answer_done",
                {
                    "answer_len": len(answer or ""),
                },
            )

            if on_complete and user_id is not None and conversation_id is not None:
                logger.info("[{}] Persisting conversation message...", request_id)
                await on_complete(user_id, conversation_id, messages, answer)
                logger.info("[{}] Conversation message persisted.", request_id)

            logger.info(
                "[{}] APG stream completed (chunked_output={}).",
                request_id,
                sent_any_chunk,
            )
            yield _sse_event(
                "apg_done",
                {
                    "status": "ok",
                    "elapsed_sec": round(time.time() - start_time, 3),
                    "timings": timings,
                },
            )
            yield "data: [DONE]\n\n"

        except Exception as exc:
            logger.error("APG generation failed: {}", exc, exc_info=True)
            yield _sse_event(
                "apg_error",
                {
                    "message": f"生成回复时出错: {exc}",
                },
            )
            yield _sse_event("apg_done", {"status": "error", "timings": {}})
            yield "data: [DONE]\n\n"

    async def generate(self, messages: List[Dict]) -> str:
        question = self._extract_question(messages)
        if not question:
            return ""
        async with self.lock:
            answer, _, _, _ = await self.pipeline.answer_async(
                question, return_details=True
            )
        return answer
