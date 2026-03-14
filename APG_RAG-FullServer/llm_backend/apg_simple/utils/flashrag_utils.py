from __future__ import annotations

from typing import Any, Deque, Dict, List, Optional, Tuple
from collections import deque
from copy import deepcopy
import asyncio
import json
import os
import random
import time
import warnings

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer
from openai import AsyncOpenAI, AsyncAzureOpenAI


# ============================================================================
# LLM rate limiting helpers
# ============================================================================


class _AsyncNoopLimiter:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class AsyncLLMRateLimiter:
    def __init__(self, max_concurrency: int, rpm: int) -> None:
        self._max_concurrency = max(0, int(max_concurrency))
        self._rpm = max(0, int(rpm))
        self._sem = (
            asyncio.Semaphore(self._max_concurrency)
            if self._max_concurrency > 0
            else None
        )
        self._lock = asyncio.Lock()
        self._timestamps: Deque[float] = deque()

    async def _acquire_rpm_slot(self) -> None:
        if self._rpm <= 0:
            return
        window = 60.0
        while True:
            now = time.monotonic()
            wait_for = 0.0
            async with self._lock:
                while self._timestamps and now - self._timestamps[0] >= window:
                    self._timestamps.popleft()
                if len(self._timestamps) < self._rpm:
                    self._timestamps.append(now)
                    return
                wait_for = window - (now - self._timestamps[0])
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            else:
                await asyncio.sleep(0)

    async def __aenter__(self):
        if self._sem is not None:
            await self._sem.acquire()
        try:
            await self._acquire_rpm_slot()
        except Exception:
            if self._sem is not None:
                self._sem.release()
            raise
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self._sem is not None:
            self._sem.release()
        return False


_GLOBAL_LLM_LIMITER: Optional[AsyncLLMRateLimiter] = None
_NOOP_LIMITER = _AsyncNoopLimiter()


def _normalize_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _get_global_llm_limiter(max_concurrency: Any, rpm: Any):
    global _GLOBAL_LLM_LIMITER
    max_c = _normalize_int(max_concurrency, 0)
    rpm_val = _normalize_int(rpm, 0)
    if max_c <= 0 and rpm_val <= 0:
        return _NOOP_LIMITER
    if _GLOBAL_LLM_LIMITER is None:
        _GLOBAL_LLM_LIMITER = AsyncLLMRateLimiter(max_c, rpm_val)
    return _GLOBAL_LLM_LIMITER


def _is_rate_limit_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status in (403, 429):
        return True
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status in (403, 429):
        return True
    message = str(exc).lower()
    if "rate limit" in message or "rpm limit" in message or "quota" in message:
        return True
    return False


def _get_retry_after(exc: Exception) -> Optional[float]:
    headers = getattr(exc, "headers", None)
    if headers is None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
    if not headers:
        return None
    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if not retry_after:
        return None
    try:
        return float(retry_after)
    except (TypeError, ValueError):
        return None


# ============================================================================
# Prompt template (OpenAI API only)
# ============================================================================


class OpenAI_API_PromptTemplate:
    """Prompt template class specifically for OpenAI API.

    This version avoids tokenizer dependencies and uses a simple
    character-based truncation heuristic.
    """

    placeholders = ["reference", "question"]
    base_system_prompt = (
        "Answer the question based on the given document only."
        " Do not use your internal knowledge or any information that is not explicitly provided in the document."
        " Only give me the answer and do not output any other words."
        "\nThe following are given documents.\n\n{reference}"
    )
    base_user_prompt = "Question: {question}"

    def __init__(
        self,
        config: Dict[str, Any],
        system_prompt: str = "",
        user_prompt: str = "",
        reference_template: Optional[str] = None,
        enable_chat: bool = True,
    ) -> None:
        self.config = config
        self.is_openai_api = config.get("framework") == "openai"
        self.max_input_len = config.get("generator_max_input_len", 8192)
        self.enable_chat = enable_chat
        self.is_chat = True

        if len(system_prompt) == 0 and len(user_prompt) == 0:
            system_prompt = self.base_system_prompt
            user_prompt = self.base_user_prompt
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.reference_template = reference_template

    def format_reference(self, retrieval_result: List[Dict[str, Any]]) -> str:
        formatted = ""
        for idx, doc_item in enumerate(retrieval_result):
            content = doc_item.get("contents", "")
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            if self.reference_template is not None:
                formatted += self.reference_template.format(
                    idx=idx, title=title, text=text
                )
            else:
                formatted += f"Doc {idx + 1}(Title: {title}) {text}\n"
        return formatted

    def truncate_prompt(self, prompt: Any) -> Any:
        if isinstance(prompt, list):
            truncated_messages = []
            total_chars = 0
            char_limit = self.max_input_len * 4
            original_total_chars = 0

            for message in prompt:
                content = message.get("content", "")
                content_length = len(content)
                original_total_chars += content_length

                if total_chars + content_length <= char_limit:
                    truncated_messages.append(message)
                    total_chars += content_length
                else:
                    remaining_chars = char_limit - total_chars
                    if remaining_chars > 0:
                        truncated_message = {
                            "role": message.get("role", "user"),
                            "content": content[:remaining_chars],
                        }
                        truncated_messages.append(truncated_message)
                    break

            truncated_total_chars = sum(len(msg.get("content", "")) for msg in truncated_messages)
            if original_total_chars > truncated_total_chars:
                exceeded_chars = max(0, original_total_chars - char_limit)
                truncated_chars = original_total_chars - truncated_total_chars
                print(
                    "[OpenAI_API_PromptTemplate] Input messages exceeded limit "
                    f"by {exceeded_chars} chars. Truncated {truncated_chars} chars "
                    f"(kept {truncated_total_chars}/{original_total_chars})."
                )
            return truncated_messages

        char_limit = self.max_input_len * 4
        original_len = len(prompt)
        if original_len > char_limit:
            half = char_limit // 2
            kept_prefix = prompt[:half]
            kept_suffix = prompt[-half:] if half > 0 else ""
            prompt = kept_prefix + "\n...[truncated]...\n" + kept_suffix
            kept_chars = len(kept_prefix) + len(kept_suffix)
            truncated_chars = original_len - kept_chars
            exceeded_chars = original_len - char_limit
            print(
                "[OpenAI_API_PromptTemplate] Input text exceeded limit "
                f"by {exceeded_chars} chars. Truncated {truncated_chars} chars "
                f"(kept {kept_chars}/{original_len})."
            )
        return prompt

    def get_string(
        self,
        question: Optional[str] = None,
        retrieval_result: Optional[List[Dict[str, Any]]] = None,
        formatted_reference: Optional[str] = None,
        previous_gen: Optional[str] = None,
        messages: Optional[Any] = None,
        **params: Any,
    ) -> Any:
        if messages is not None:
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]

            if isinstance(messages, list):
                formatted_messages = []
                for msg in messages:
                    if isinstance(msg, dict) and "content" in msg:
                        formatted_messages.append(
                            {
                                "role": msg.get("role", "user"),
                                "content": msg["content"],
                            }
                        )
                    elif isinstance(msg, str):
                        formatted_messages.append({"role": "user", "content": msg})
                return self.truncate_prompt(formatted_messages)

        if formatted_reference is None:
            if retrieval_result is not None:
                formatted_reference = self.format_reference(retrieval_result)
            else:
                formatted_reference = ""

        input_params = {"question": question, "reference": formatted_reference}
        input_params.update(**params)

        system_prompt = self.system_prompt.format(**input_params)
        user_prompt = self.user_prompt.format(**input_params)

        input_messages = []
        if system_prompt != "":
            input_messages.append({"role": "system", "content": system_prompt})
        if user_prompt != "":
            input_messages.append({"role": "user", "content": user_prompt})

        return self.truncate_prompt(input_messages)


# ============================================================================
# OpenAI generator (API)
# ============================================================================


class OpenaiGenerator:
    """OpenAI API generator (async-first)."""

    def __init__(self, config: Dict[str, Any], need_tokenizer: bool = False) -> None:
        self.model_name = config["generator_model"]
        self.batch_size = config.get("generator_batch_size", 4)
        self.generation_params = config.get("generation_params", {})

        self.openai_setting = config.get("openai_setting", {}) or {}
        api_key = self.openai_setting.get("api_key") or os.getenv("OPENAI_API_KEY")
        base_url = self.openai_setting.get("base_url")
        api_type = self.openai_setting.get("api_type")

        if api_type == "azure":
            azure_params = {"api_key": api_key}
            if base_url:
                azure_params["azure_endpoint"] = base_url
            for key, value in self.openai_setting.items():
                if key not in ["api_type", "api_key", "base_url"]:
                    azure_params[key] = value
            self.client = AsyncAzureOpenAI(**azure_params)
        else:
            openai_params = {"api_key": api_key}
            if base_url:
                openai_params["base_url"] = base_url
            for key, value in self.openai_setting.items():
                if key not in ["api_type", "api_key", "base_url"]:
                    openai_params[key] = value
            self.client = AsyncOpenAI(**openai_params)

        self._limiter = _get_global_llm_limiter(
            config.get("llm_max_concurrency", 0),
            config.get("llm_rate_limit_rpm", 0),
        )
        self._max_retries = max(0, _normalize_int(config.get("llm_max_retries", 0), 0))
        try:
            self._retry_backoff = float(config.get("llm_retry_backoff", 1.0) or 1.0)
        except (TypeError, ValueError):
            self._retry_backoff = 1.0

        if need_tokenizer:
            import tiktoken

            self.tokenizer = tiktoken.encoding_for_model(self.model_name)
        else:
            self.tokenizer = None

    async def get_response(self, input_messages: List[Dict[str, str]], **params: Any):
        last_exc: Optional[Exception] = None
        for attempt in range(self._max_retries + 1):
            try:
                async with self._limiter:
                    response = await self.client.chat.completions.create(
                        model=self.model_name, messages=input_messages, **params
                    )
                return response.choices[0]
            except Exception as exc:
                last_exc = exc
                if not _is_rate_limit_error(exc) or attempt >= self._max_retries:
                    raise
                retry_after = _get_retry_after(exc)
                if retry_after is not None:
                    sleep_for = max(0.0, retry_after)
                else:
                    backoff = max(0.0, self._retry_backoff)
                    sleep_for = backoff * (2**attempt) if backoff > 0 else 0.5
                    sleep_for += random.uniform(0.0, min(0.5, sleep_for / 4))
                await asyncio.sleep(sleep_for)
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("OpenAI request failed without an exception.")

    async def get_batch_response(
        self,
        input_list: List[List[Dict[str, str]]],
        batch_size: int,
        show_progress: bool = False,
        **params: Any,
    ) -> List[Any]:
        total_input = [self.get_response(input_messages, **params) for input_messages in input_list]
        all_result = []

        indices = range(0, len(input_list), batch_size)
        if show_progress:
            try:
                from tqdm import tqdm

                indices = tqdm(indices, desc="Generation process: ")
            except Exception:
                pass

        for idx in indices:
            batch_input = total_input[idx : idx + batch_size]
            batch_result = await asyncio.gather(*batch_input)
            all_result.extend(batch_result)

        return all_result

    def _normalize_generation_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        generation_params = deepcopy(self.generation_params)
        generation_params.update(params)

        if "do_sample" in generation_params:
            generation_params.pop("do_sample")

        max_tokens = generation_params.pop("max_tokens", None)
        max_new_tokens = generation_params.pop("max_new_tokens", None)
        if max_tokens is not None:
            generation_params["max_tokens"] = max_tokens
        elif max_new_tokens is not None:
            generation_params["max_tokens"] = max_new_tokens

        if generation_params.get("n") is not None:
            generation_params["n"] = 1
            warnings.warn("Set n to 1. It can minimize costs.")
        else:
            generation_params["n"] = 1

        return generation_params

    def generate(
        self,
        input_list: List[List[Dict[str, str]]],
        batch_size: Optional[int] = None,
        return_scores: bool = False,
        **params: Any,
    ) -> Any:
        if input_list and isinstance(input_list[0], dict):
            input_list = [input_list]

        if batch_size is None:
            batch_size = self.batch_size

        generation_params = self._normalize_generation_params(params)
        if return_scores:
            generation_params["logprobs"] = True

        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

        result = loop.run_until_complete(
            self.get_batch_response(
                input_list,
                batch_size,
                show_progress=generation_params.pop("show_progress", False),
                **generation_params,
            )
        )

        scores = []
        response_text = []
        for res in result:
            response_text.append(res.message.content)
            if return_scores:
                score = np.exp([token.logprob for token in res.logprobs.content])
                scores.append(score)
        if return_scores:
            return response_text, scores
        return response_text

    async def generate_async(
        self,
        input_list: List[List[Dict[str, str]]],
        batch_size: Optional[int] = None,
        return_scores: bool = False,
        **params: Any,
    ) -> Any:
        if input_list and isinstance(input_list[0], dict):
            input_list = [input_list]

        if batch_size is None:
            batch_size = self.batch_size

        generation_params = self._normalize_generation_params(params)
        if return_scores:
            generation_params["logprobs"] = True

        result = await self.get_batch_response(
            input_list,
            batch_size,
            show_progress=generation_params.pop("show_progress", False),
            **generation_params,
        )

        scores = []
        response_text = []
        for res in result:
            response_text.append(res.message.content)
            if return_scores:
                score = np.exp([token.logprob for token in res.logprobs.content])
                scores.append(score)
        if return_scores:
            return response_text, scores
        return response_text


# ============================================================================
# Retriever utilities + Encoder
# ============================================================================


def load_model(model_path: str, use_fp16: bool = False) -> Tuple[Any, Any]:
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Please check CUDA_VISIBLE_DEVICES and GPU setup."
        )

    try:
        model.cuda()
    except (RuntimeError, torch.cuda.DeferredCudaCallError) as exc:
        raise RuntimeError(
            "CUDA initialization failed. Check GPU availability and memory."
        ) from exc

    if use_fp16:
        model = model.half()

    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    return model, tokenizer


def pooling(pooler_output, last_hidden_state, attention_mask=None, pooling_method: str = "mean"):
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(
            ~attention_mask[..., None].bool(), 0.0
        )
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    if pooling_method == "cls":
        return last_hidden_state[:, 0]
    if pooling_method == "pooler":
        return pooler_output
    raise NotImplementedError("Pooling method not implemented.")


def set_default_instruction(model_name: str, is_query: bool = True, is_zh: bool = False) -> str:
    instruction = ""
    if "e5" in model_name.lower():
        instruction = "query: " if is_query else "passage: "

    if "bge" in model_name.lower():
        if is_query:
            if "zh" in model_name.lower() or is_zh:
                instruction = "Represent this sentence for searching relevant passages: "
            else:
                instruction = "Represent this sentence for searching relevant passages: "

    return instruction


def parse_query(model_name: str, query_list: Any, instruction: Optional[str] = None):
    def is_zh(text: str) -> bool:
        import unicodedata

        zh_char = 0
        for char in text:
            try:
                if "CJK" in unicodedata.name(char):
                    zh_char += 1
            except Exception:
                continue
        if len(text) == 0:
            return False
        return zh_char / len(text) > 0.2

    if isinstance(query_list, str):
        query_list = [query_list]

    if instruction is not None:
        instruction = instruction.strip() + " "
    else:
        instruction = set_default_instruction(
            model_name, is_query=True, is_zh=is_zh(query_list[0])
        )

    return [instruction + query for query in query_list]


class Encoder:
    """Minimal encoder wrapper for retrieval embeddings."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        pooling_method: str,
        max_length: int,
        use_fp16: bool,
        instruction: str,
    ) -> None:
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self.instruction = instruction

        self.model, self.tokenizer = load_model(model_path=model_path, use_fp16=use_fp16)

    @torch.inference_mode()
    def encode(self, query_list: List[str], is_query: bool = True) -> np.ndarray:
        query_list = parse_query(self.model_name, query_list, self.instruction)
        inputs = self.tokenizer(
            query_list,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        if "T5" in type(self.model).__name__:
            decoder_input_ids = torch.zeros(
                (inputs["input_ids"].shape[0], 1), dtype=torch.long
            ).to(inputs["input_ids"].device)
            output = self.model(
                **inputs, decoder_input_ids=decoder_input_ids, return_dict=True
            )
            query_emb = output.last_hidden_state[:, 0, :]
        else:
            output = self.model(**inputs, return_dict=True)
            query_emb = pooling(
                output.pooler_output,
                output.last_hidden_state,
                inputs["attention_mask"],
                self.pooling_method,
            )

        query_emb = torch.nn.functional.normalize(query_emb, dim=-1)
        query_emb = query_emb.detach().cpu().numpy().astype(np.float32, order="C")
        return query_emb


# ============================================================================
# Retriever (API-based dense retriever only)
# ============================================================================


class BaseRetriever:
    """Minimal retriever base with optional cache support."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.retrieval_method = config.get("retrieval_method")
        self.topk = config.get("retrieval_topk", 5)

        self.save_cache = config.get("save_retrieval_cache", False)
        self.use_cache = config.get("use_retrieval_cache", False)
        self.cache_path = config.get("retrieval_cache_path")

        self.cache = {}
        if self.use_cache and self.cache_path:
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}

        if self.save_cache:
            save_dir = config.get("save_dir", ".")
            self.cache_save_path = os.path.join(save_dir, "retrieval_cache.json")

    def _save_cache(self) -> None:
        if not self.save_cache:
            return
        try:
            with open(self.cache_save_path, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _search(self, query: str, num: int, return_score: bool):
        raise NotImplementedError

    def _batch_search(self, query_list: List[str], num: int, return_score: bool):
        raise NotImplementedError

    def search(self, query: str, num: Optional[int] = None, return_score: bool = False):
        if num is None:
            num = self.topk

        if self.use_cache and query in self.cache:
            cached = self.cache[query][:num]
            if return_score:
                return cached, [item.get("score", 0.0) for item in cached]
            return cached

        result = self._search(query, num, return_score)
        if self.save_cache:
            if return_score:
                docs, scores = result
            else:
                docs = result
                scores = [item.get("score", 0.0) for item in docs]
            for doc, score in zip(docs, scores):
                if isinstance(doc, dict):
                    doc["score"] = score
            self.cache[query] = docs
        return result

    def batch_search(
        self,
        query_list: List[str],
        num: Optional[int] = None,
        return_score: bool = False,
    ):
        if num is None:
            num = self.topk
        if isinstance(query_list, str):
            query_list = [query_list]
        return self._batch_search(query_list, num, return_score)


class API_DenseRetriever(BaseRetriever):
    """API-based dense retriever (HTTP)."""

    def __init__(self, config: Dict[str, Any]) -> None:
        if "index_path" not in config:
            config["index_path"] = ""
        if "corpus_path" not in config:
            config["corpus_path"] = ""

        super().__init__(config)

        if config.get("api_base_url"):
            self.api_base_url = str(config["api_base_url"]).rstrip("/")
        else:
            api_host = config.get("api_host", "127.0.0.1")
            api_port = config.get("api_port", 8000)
            self.api_base_url = f"http://{api_host}:{api_port}"

        self.api_timeout = config.get("api_timeout", 30)
        self.retrieve_endpoint = f"{self.api_base_url}/retrieve"

        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        try:
            self._test_connection()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to connect to retrieval API: {self.retrieve_endpoint}"
            ) from exc

    def _test_connection(self) -> None:
        try:
            self.session.get(f"{self.api_base_url}/docs", timeout=5)
        except requests.exceptions.RequestException:
            payload = {"queries": ["test"], "topk": 1, "return_scores": False}
            response = self.session.post(
                self.retrieve_endpoint, json=payload, timeout=5
            )
            response.raise_for_status()

    def _search(self, query: str, num: int, return_score: bool):
        payload = {"queries": [query], "topk": num, "return_scores": return_score}
        try:
            response = self.session.post(
                self.retrieve_endpoint, json=payload, timeout=self.api_timeout
            )
            response.raise_for_status()
            result = response.json()

            if "result" not in result or len(result["result"]) == 0:
                return ([], []) if return_score else []

            query_result = result["result"][0]
            if not isinstance(query_result, list):
                query_result = []

            if return_score:
                documents = []
                scores = []
                for item in query_result:
                    if isinstance(item, dict) and "document" in item:
                        documents.append(item["document"])
                        scores.append(item.get("score", 0.0))
                    else:
                        documents.append(item)
                        scores.append(item.get("score", 0.0) if isinstance(item, dict) else 0.0)
                return documents, scores
            return query_result

        except requests.exceptions.Timeout:
            warnings.warn(f"Retrieval request timed out after {self.api_timeout}s")
            return ([], []) if return_score else []
        except requests.exceptions.ConnectionError as exc:
            warnings.warn(f"Failed to connect to retrieval API: {self.retrieve_endpoint}")
            raise RuntimeError(
                f"Failed to connect to retrieval API: {self.retrieve_endpoint}"
            ) from exc
        except requests.exceptions.HTTPError as exc:
            error_msg = str(exc)
            if hasattr(exc, "response") and exc.response is not None:
                try:
                    error_msg += f", response: {exc.response.text}"
                except Exception:
                    pass
            warnings.warn(f"Retrieval API returned error: {error_msg}")
            raise RuntimeError(f"Retrieval API returned error: {error_msg}") from exc

    async def asearch(self, query: str, num: Optional[int] = None, return_score: bool = False):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._search, query, num or self.topk, return_score)

    def _batch_search(self, query_list: List[str], num: int, return_score: bool):
        if isinstance(query_list, str):
            query_list = [query_list]

        payload = {"queries": query_list, "topk": num, "return_scores": return_score}
        try:
            response = self.session.post(
                self.retrieve_endpoint, json=payload, timeout=self.api_timeout
            )
            response.raise_for_status()
            result = response.json()

            if "result" not in result:
                empty = [[] for _ in query_list]
                return (empty, empty) if return_score else empty

            api_results = result["result"]
            if return_score:
                all_docs = []
                all_scores = []
                for query_result in api_results:
                    documents = []
                    scores = []
                    if not isinstance(query_result, list):
                        query_result = []
                    for item in query_result:
                        if isinstance(item, dict) and "document" in item:
                            documents.append(item["document"])
                            scores.append(item.get("score", 0.0))
                        else:
                            documents.append(item)
                            scores.append(item.get("score", 0.0) if isinstance(item, dict) else 0.0)
                    all_docs.append(documents)
                    all_scores.append(scores)
                return all_docs, all_scores

            return api_results

        except requests.exceptions.Timeout:
            warnings.warn(f"Retrieval request timed out after {self.api_timeout}s")
            empty = [[] for _ in query_list]
            return (empty, empty) if return_score else empty


# ============================================================================
# Factory helpers
# ============================================================================


def get_generator(config: Dict[str, Any], **params: Any):
    framework = config.get("framework")
    if framework != "openai":
        raise NotImplementedError(
            "Only the 'openai' framework is supported in apg_simple flashrag_utils."
        )
    return OpenaiGenerator(config, **params)


def get_retriever(config: Dict[str, Any]):
    retrieval_method = config.get("retrieval_method")
    if retrieval_method == "api_dense":
        return API_DenseRetriever(config)
    raise NotImplementedError(
        "Only 'api_dense' retrieval is supported in apg_simple flashrag_utils."
    )


# ============================================================================
# Minimal pipeline base
# ============================================================================


class _NoopEvaluator:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.enabled = bool(config.get("metrics"))

    def evaluate(self, data: Any):
        if self.enabled:
            print(
                "[BasicPipeline] Evaluation metrics are disabled in apg_simple flashrag_utils."
            )
        return {}


def _get_config_value(config: Any, key: str, default: Any = None) -> Any:
    if hasattr(config, "get"):
        return config.get(key, default)
    try:
        return config[key]
    except Exception:
        return default


class BasicPipeline:
    """Minimal pipeline base for APG usage."""

    def __init__(self, config: Any, prompt_template: Optional[Any] = None) -> None:
        self.config = config
        self.device = _get_config_value(config, "device")
        self.retriever = None
        self.evaluator = _NoopEvaluator(config)
        self.save_retrieval_cache = _get_config_value(config, "save_retrieval_cache", False)

        if prompt_template is None:
            framework = _get_config_value(config, "framework")
            if framework == "openai":
                prompt_template = OpenAI_API_PromptTemplate(config)
            else:
                raise NotImplementedError(
                    "Only the 'openai' framework is supported in apg_simple flashrag_utils."
                )
        self.prompt_template = prompt_template

    def run(self, dataset: Any):
        raise NotImplementedError

    def evaluate(self, dataset: Any, do_eval: bool = True, pred_process_fun: Optional[Any] = None):
        if pred_process_fun is not None:
            raw_pred = dataset.pred
            processed_pred = [pred_process_fun(pred) for pred in raw_pred]
            dataset.update_output("raw_pred", raw_pred)
            dataset.update_output("pred", processed_pred)

        if do_eval:
            eval_result = self.evaluator.evaluate(dataset)
            if eval_result:
                print(eval_result)

        if self.save_retrieval_cache and self.retriever is not None:
            if hasattr(self.retriever, "_save_cache"):
                self.retriever._save_cache()

        return dataset
