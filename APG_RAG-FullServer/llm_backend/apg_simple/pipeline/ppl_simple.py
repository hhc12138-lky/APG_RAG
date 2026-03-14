import sys
from pathlib import Path

sys.path.append("/root/mount/ReasoningRAG/APG_RAG")
LLM_BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(LLM_BACKEND_DIR) not in sys.path:
    sys.path.append(str(LLM_BACKEND_DIR))

import os
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from time import time, sleep
import asyncio

from tqdm import tqdm
from app.core.logger import get_logger
from apg_simple.utils.flashrag_utils import (
    BasicPipeline,
    OpenAI_API_PromptTemplate,
    get_generator,
    get_retriever,
)

from apg_ppl.src.module.graph import Graph, Node
from apg_ppl.src.module.planning_module import PlanningModule
from apg_ppl.src.module.reasoning_module import ReasoningModule
from apg_ppl.utils.graph_visualize import get_visualizer
from apg_ppl.utils.Timer import Timer, TimerManager

# 导入句子重排序服务客户端（必需）
from Server.sentence_rerank_server.client import SentenceRerankClient

# 决定精炼模块的实现形式
from apg_ppl.src.module.simple_refiner_module import RefinerModule

logger = get_logger(service="apg_pipeline")


class APGPipeline_Simple(BasicPipeline):
    """
    新版 APG Pipeline：
    - 使用“动作 + 结点分离”的新图结构与规划模块
    - 仅两种结点：问题结点 Question、检索结点 Retrieval
    - 四种动作：query / retrieve / answer / stop

    Simple版本没有句子过滤，refiner使用的也是simple_refiner_module
    """

    def __init__(
        self,
        config,
        prompt_template=None,
        retriever=None,
        generator=None,
        max_iterations: int = 8,
        enable_visualizer: bool = False,
        visualizer_host: str = "localhost",
        visualizer_port: int = 5000,
        use_concise_answer: bool = True,
    ) -> None:
        init_start = time()
        super().__init__(config, prompt_template)

        # 获取基础配置
        base_config_dict = dict(self.config.final_config)

        # 获取句子过滤配置标志
        self.use_sentence_filter = base_config_dict.get("use_sentence_filter", False)
        logger.info(
            "APGPipeline init started (max_iterations={}, sentence_filter={}, visualizer={})",
            max_iterations,
            self.use_sentence_filter,
            enable_visualizer,
        )

        # 初始化各个组件
        logger.info("APGPipeline init: creating retriever...")
        self.retriever = retriever or get_retriever(config)
        logger.info("APGPipeline init: retriever ready.")
        logger.info("APGPipeline init: creating role generators...")
        self._initialize_generators(base_config_dict)
        logger.info("APGPipeline init: role generators ready.")
        logger.info("APGPipeline init: creating modules...")
        self._initialize_modules()
        logger.info("APGPipeline init: modules ready.")
        # 只有当 use_sentence_filter 为 True 时才初始化句子重排客户端
        if self.use_sentence_filter:
            logger.info("APGPipeline init: creating sentence rerank client...")
            self._initialize_sentence_rerank_client(base_config_dict)
            logger.info("APGPipeline init: sentence rerank client ready.")
        else:
            self.sentence_rerank_client = None

        # 基本配置
        self.max_iterations = max_iterations
        self.use_concise_answer = use_concise_answer

        # 可视化设置
        self._initialize_visualizer(enable_visualizer, visualizer_host, visualizer_port)
        logger.info("APGPipeline init finished in {:.2f}s.", time() - init_start)

    # ==================== 初始化辅助函数 ====================

    def _initialize_generators(self, base_config_dict: Dict[str, Any]) -> None:
        """初始化各种角色的生成器"""
        env_cfg = base_config_dict.get("env_config", {}) or {}

        def _build_role_generator(model_key: str, base_url_key: str, api_key_key: str):
            """
            为不同角色构造临时 config，并据此初始化各自的 generator。

            get_generator 只依赖于 config["framework"]、config["generator_model"]
            以及 openai_setting 里的 api_key/base_url，因此这里按角色覆盖。
            """
            tmp = dict(base_config_dict)

            # 默认使用全局 MODEL / API_KEY / BASE_URL
            default_model = env_cfg.get("MODEL", tmp.get("generator_model"))
            default_api_key = env_cfg.get(
                "API_KEY", tmp.get("openai_setting", {}).get("api_key")
            )
            default_base_url = env_cfg.get(
                "BASE_URL", tmp.get("openai_setting", {}).get("base_url")
            )

            model = env_cfg.get(model_key, default_model)
            api_key = env_cfg.get(api_key_key, default_api_key)
            base_url = env_cfg.get(base_url_key, default_base_url)

            tmp["framework"] = "openai"  # 明确指定为 openai 框架
            tmp["generator_model"] = model

            openai_setting = dict(tmp.get("openai_setting", {}))
            openai_setting["api_key"] = api_key
            openai_setting["base_url"] = base_url
            tmp["openai_setting"] = openai_setting

            return get_generator(tmp)

        # 打印当前是否使用独立子模型或默认模型 API
        base_model = env_cfg.get("MODEL")
        base_base_url = env_cfg.get("BASE_URL")
        role_flags = [
            ("PLAN", "USE_PLAN_MODEL", "PLAN_MODEL", "PLAN_BASE_URL"),
            (
                "REASON_ANSWER",
                "USE_REASON_ANSWER",
                "REASON_ANSWER_MODEL",
                "REASON_ANSWER_BASE_URL",
            ),
            (
                "REASON_CONCLUDE",
                "USE_REASON_CONCLUDE",
                "REASON_CONCLUDE_MODEL",
                "REASON_CONCLUDE_BASE_URL",
            ),
            (
                "REFINER",
                "USE_REFINER_MODEL",
                "REFINER_MODEL_MODEL",
                "REFINER_MODEL_BASE_URL",
            ),
        ]
        used_custom = False
        for role_name, use_key, model_key, base_url_key in role_flags:
            if env_cfg.get(use_key):
                used_custom = True
                logger.info(
                    "[APGPipeline] {} 使用独立模型: model={}, base_url={}",
                    role_name,
                    env_cfg.get(model_key),
                    env_cfg.get(base_url_key),
                )
        if not used_custom:
            logger.info(
                "[APGPipeline] 所有子模块使用默认模型 API: model={}, base_url={}",
                base_model,
                base_base_url,
            )

        # 四种角色的生成器
        self.plan_generator = _build_role_generator(
            "PLAN_MODEL", "PLAN_BASE_URL", "PLAN_API_KEY"
        )
        self.refiner_generator = _build_role_generator(
            "REFINER_MODEL_MODEL", "REFINER_MODEL_BASE_URL", "REFINER_MODEL_API_KEY"
        )
        self.reason_answer_generator = _build_role_generator(
            "REASON_ANSWER_MODEL", "REASON_ANSWER_BASE_URL", "REASON_ANSWER_API_KEY"
        )
        self.reason_conclude_generator = _build_role_generator(
            "REASON_CONCLUDE_MODEL",
            "REASON_CONCLUDE_BASE_URL",
            "REASON_CONCLUDE_API_KEY",
        )
        self.default_generator = _build_role_generator("MODEL", "BASE_URL", "API_KEY")

    def _initialize_modules(self) -> None:
        """初始化规划、精炼、推理模块"""
        self.planning_module = PlanningModule(
            self.config, self.plan_generator, self.prompt_template
        )
        self.refiner_module = RefinerModule(
            self.config, self.refiner_generator, self.prompt_template
        )
        self.reasoning_module = ReasoningModule(
            self.config,
            qa_generator=self.reason_answer_generator,
            summary_generator=self.reason_conclude_generator,
            default_generator=self.default_generator,
            prompt_template=self.prompt_template,
        )

    def _initialize_sentence_rerank_client(
        self, base_config_dict: Dict[str, Any]
    ) -> None:
        """初始化句子重排序服务客户端（必需，连接失败会报错）"""
        sentence_rerank_service_url = base_config_dict.get(
            "sentence_rerank_service_url", None
        )
        sentence_rerank_service_timeout = base_config_dict.get(
            "sentence_rerank_service_timeout", 300.0
        )

        if not sentence_rerank_service_url:
            raise ValueError(
                "必须配置 sentence_rerank_service_url。"
                "请在配置文件中设置句子重排序服务的 URL，例如: 'http://localhost:8001'"
            )

        print(
            f"[APGPipeline] 初始化句子重排序服务客户端: {sentence_rerank_service_url}"
        )
        self.sentence_rerank_client = SentenceRerankClient(
            base_url=sentence_rerank_service_url,
            timeout=sentence_rerank_service_timeout,
        )
        # 延迟连接：不在初始化时连接，在首次使用时连接（在正确的事件循环中）
        # 这样可以避免事件循环冲突问题

    def _initialize_visualizer(
        self, enable_visualizer: bool, visualizer_host: str, visualizer_port: int
    ) -> None:
        """初始化可视化器"""
        self._visualizer_enabled = enable_visualizer
        self._visualizer_blocked = False
        self.visualizer = None
        if enable_visualizer:
            try:
                self.visualizer = get_visualizer(
                    host=visualizer_host, port=visualizer_port
                )
            except Exception as exc:  # pylint: disable=broad-except
                print(f"[GraphVisualizer] Failed to initialize: {exc}")
                self._visualizer_enabled = False

    # ------------------------------------------------------------------ #
    # 可视化辅助
    # ------------------------------------------------------------------ #
    def _update_visualizer(self, graph: Graph, visualizer=None) -> None:
        visualizer = visualizer or self.visualizer
        if not visualizer or not self._visualizer_enabled or self._visualizer_blocked:
            return
        try:
            visualizer.update(graph)
        except Exception as exc:  # pylint: disable=broad-except
            print(f"[GraphVisualizer] update failed: {exc}")

    @staticmethod
    def _extract_plan_progress(iter_recorder: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        planning = (iter_recorder or {}).get("planning") if isinstance(iter_recorder, dict) else None
        output = planning.get("output") if isinstance(planning, dict) else None
        if not isinstance(output, dict):
            return {
                "plan_action": None,
                "plan_action_type": None,
                "plan_items": [],
                "plan_raw_output": None,
            }

        action = output.get("action")
        if not isinstance(action, dict):
            action = None
        action_type = action.get("type") if isinstance(action, dict) else None
        items = action.get("items") if isinstance(action, dict) else []
        raw_output = output.get("raw_output")

        return {
            "plan_action": action,
            "plan_action_type": str(action_type) if action_type is not None else None,
            "plan_items": items if isinstance(items, list) else [],
            "plan_raw_output": str(raw_output) if raw_output is not None else None,
        }

    def _build_progress_snapshot(
        self,
        *,
        iter_num: Any,
        action_type: str,
        items_count: int,
        graph: Graph,
        iter_recorder: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        snapshot: Dict[str, Any] = {
            "iter_num": iter_num,
            "action_type": action_type,
            "items_count": items_count,
            "graph_json": graph.to_json(),
        }
        snapshot.update(self._extract_plan_progress(iter_recorder))
        return snapshot

    # ------------------------------------------------------------------ #
    # 各类动作执行逻辑
    # ------------------------------------------------------------------ #
    # 问题动作
    def _execute_query_action(
        self,
        graph: Graph,
        items: List[Dict[str, Any]],
        *,
        visualizer=None,
    ) -> None:
        """
        问题动作：
        - 为每个 item 构造新的 Question 结点；
        - 使用 parent_node_id 建立父子关系。
        """
        for item in items:
            instruction = item.get("instruction", "")
            parent_ids = item.get("parent_node_id", []) or []
            graph.add_question_node(
                instruction=instruction,
                parent_ids=parent_ids,
                visualizer=visualizer,
            )

    # 检索动作(内含refiner + reasoning)
    def _execute_retrieve_action(
        self,
        graph: Graph,
        items: List[Dict[str, Any]],
        *,
        visualizer=None,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        检索动作（同步版本）：
        - 为每个 item 构造新的 Retrieval 结点并立即执行检索 + 精炼（同步）；
        - 所有新检索结点完成后，对对应问题父结点进行一次 retrieve_node_reason。

        如果提供了 recorder，会记录完整的检索过程。
        """
        # 记录本轮涉及到的父问题结点 id
        touched_parent_ids: List[str] = []

        # 初始化 recorder 结构
        if recorder is not None:
            recorder["retrieval"] = {
                "items": [],
                "retrieve_node_reason": [],
            }

        for item in items:
            instruction = item.get("instruction", "")
            parent_ids = item.get("parent_node_id", []) or []
            if not parent_ids:
                continue

            parent_qid = parent_ids[0]
            parent_node = graph.get_node(parent_qid)
            if parent_node is None or parent_node.node_type != "Question":
                continue

            # 初始化 item 记录
            item_record = {
                "instruction": instruction,
                "parent_node_id": parent_ids,
                "retrieval": None,
                "refiner": None,
            }
            if recorder is not None:
                recorder["retrieval"]["items"].append(item_record)

            # 1) 构造检索结点
            retrieval_node = graph.add_retrieval_node(
                instruction=instruction,
                parent_question_id=parent_qid,
                visualizer=visualizer,
            )

            # 2) 实际执行检索（同步版本）
            topk = self.config.get("retrieval_topk", 3)
            # 获取检索超时时间（默认30秒）
            api_timeout = self.config.get("api_timeout", 30)

            try:
                retrieval_results = self.retriever.search(
                    instruction,
                    num=topk,
                    return_score=False,
                )
            except Exception as exc:
                # 第一次检索失败，打印错误并等待后重试
                print(f"[APGPipeline] 检索失败，错误信息: {exc}")
                print(f"[APGPipeline] 等待 {api_timeout * 3} 秒后重试...")
                sleep(api_timeout * 3)

                # 重试一次
                try:
                    retrieval_results = self.retriever.search(
                        instruction,
                        num=topk,
                        return_score=False,
                    )
                except Exception as retry_exc:
                    # 重试还是失败，抛出异常
                    raise RuntimeError(
                        f"[APGPipeline] 检索重试后仍然失败，"
                        f"question={instruction!r}, topk={topk}, "
                        f"first_error={exc}, retry_error={retry_exc}"
                    ) from retry_exc

            # 检查检索结果是否为空（认为是异常情况）
            if not retrieval_results:
                raise RuntimeError(
                    f"[APGPipeline] Retriever 返回空结果，可能存在检索服务异常，"
                    f"question={instruction!r}, topk={topk}"
                )

            # 记录检索输入输出
            if recorder is not None:
                item_record["retrieval"] = {
                    "input": {
                        "query": instruction,
                        "topk": topk,
                    },
                    "output": retrieval_results,
                }

            # 检索结果进行句子过滤（仅在 use_sentence_filter 为 True 时执行）
            if retrieval_results and self.use_sentence_filter:
                base_config_dict = dict(self.config.final_config)

                # 使用服务进行句子过滤（同步函数中运行异步代码）
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    retrieval_results = loop.run_until_complete(
                        self.sentence_rerank_client.filter_retrieval_results(
                            question=instruction,
                            retrieval_results=retrieval_results,
                            config=base_config_dict,
                        )
                    )
                finally:
                    loop.close()

                # 句子重排返回结果为空也视为异常
                if not retrieval_results:
                    raise RuntimeError(
                        "[APGPipeline] SentenceRerankClient 返回空结果，"
                        f"question={instruction!r}"
                    )

                # 更新 recorder 中的过滤后结果
                if recorder is not None:
                    item_record["retrieval"]["output_filtered"] = retrieval_results

            # 3) 使用 refiner 进行精炼（同步版本，没有有效信息则返回 none ）
            refined_text = ""
            if retrieval_results:
                refiner_recorder = {}
                refined_text = self.refiner_module.refine(
                    question=instruction,
                    retrieval_result=retrieval_results,
                    recorder=refiner_recorder if recorder is not None else None,
                )

                # 记录 refiner 输入输出
                if recorder is not None:
                    item_record["refiner"] = refiner_recorder

            if isinstance(refined_text, str) and refined_text.strip().lower() != "none":
                retrieval_node.result = refined_text
            else:
                retrieval_node.result = "No useful evidence found."

            touched_parent_ids.append(parent_qid)

        # 4) 对所有涉及到的父问题结点各进行一次 retrieve_node_reason
        # 这个环节很关键，其产出的result对于规划图的下一次动作有着指导作用
        for qid in sorted(set(touched_parent_ids)):
            qnode = graph.get_node(qid)
            if qnode is not None and qnode.node_type == "Question":
                reason_recorder = {}
                self.reasoning_module.retrieve_node_reason(
                    graph,
                    qnode,
                    recorder=reason_recorder if recorder is not None else None,
                )
                if recorder is not None:
                    recorder["retrieval"]["retrieve_node_reason"].append(
                        reason_recorder
                    )
                print(f"self.reasoning_module.retrieve_node_reason Done!")

        # 检查并终止过多检索的结点
        # 检查touched_parent_ids：如果问题节点关联的检索节点数量超过阈值，则终止该节点
        for qid in sorted(set(touched_parent_ids)):
            qnode = graph.get_node(qid)
            if qnode is not None and qnode.node_type == "Question":
                terminated_ids = graph.check_and_terminate_question_nodes(
                    question_node=qnode, threshold=5
                )

                # 对被终止的节点，更新其 result 字段，添加终止说明
                for terminated_id in terminated_ids:
                    terminated_node = graph.get_node(terminated_id)
                    if terminated_node is not None:
                        termination_note = "\n\nNote: This node has performed too many retrievals but still cannot be resolved, so the reasoning is terminated. Please try generating new questions to solve this problem."
                        if terminated_node.result:
                            terminated_node.result = (
                                terminated_node.result + termination_note
                            )
                        else:
                            terminated_node.result = termination_note.strip()

    async def _execute_retrieve_action_async(
        self,
        graph: Graph,
        items: List[Dict[str, Any]],
        *,
        visualizer=None,
        recorder: Optional[Dict[str, Any]] = None,
        timing_acc: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        检索动作（异步版本）：
        - 为每个 item 构造新的 Retrieval 结点并立即执行检索 + 精炼（异步并发）；
        - 每个任务之间延迟1秒启动，给检索后端缓冲时间；
        - 所有新检索结点完成后，对对应问题父结点并发执行 retrieve_node_reason_async。

        如果提供了 recorder，会记录完整的检索过程。
        """
        logger.info("APGPipeline retrieval action started (items={}).", len(items or []))
        if timing_acc is not None:
            timing_acc.setdefault("retrieval_api_sec", 0.0)
            timing_acc.setdefault("sentence_filter_sec", 0.0)
            timing_acc.setdefault("refiner_sec", 0.0)
            timing_acc.setdefault("retrieve_node_reason_sec", 0.0)
            timing_acc.setdefault("retrieval_items", 0)
            timing_acc.setdefault("sentence_filter_items", 0)
            timing_acc.setdefault("refiner_items", 0)
            timing_acc.setdefault("retrieve_node_reason_items", 0)
        # 记录本轮涉及到的父问题结点 id（使用集合避免重复）
        touched_parent_ids: set = set()

        # 初始化 recorder 结构
        if recorder is not None:
            recorder["retrieval"] = {
                "items": [],
                "retrieve_node_reason": [],
            }

        # 用于存储每个item的记录
        item_records = []

        async def _handle_single_item(item: Dict[str, Any], item_idx: int):
            instruction = item.get("instruction", "")
            parent_ids = item.get("parent_node_id", []) or []
            if not parent_ids:
                logger.warning(
                    "APGPipeline retrieval item {} skipped: missing parent_node_id.",
                    item_idx,
                )
                return

            parent_qid = parent_ids[0]
            parent_node = graph.get_node(parent_qid)
            if parent_node is None or parent_node.node_type != "Question":
                logger.warning(
                    "APGPipeline retrieval item {} skipped: invalid parent node {}.",
                    item_idx,
                    parent_qid,
                )
                return

            # 初始化 item 记录
            item_record = {
                "instruction": instruction,
                "parent_node_id": parent_ids,
                "retrieval": None,
                "refiner": None,
            }
            if recorder is not None:
                item_records.append((item_idx, item_record))

            # 1) 构造检索结点
            retrieval_node = graph.add_retrieval_node(
                instruction=instruction,
                parent_question_id=parent_qid,
                visualizer=visualizer,
            )

            # 2) 实际执行检索（使用异步接口）
            topk = self.config.get("retrieval_topk", 3)
            # 获取检索超时时间（默认30秒）
            api_timeout = self.config.get("api_timeout", 30)
            logger.info(
                "APGPipeline retrieval item {} started (parent={}, topk={}, query_len={}).",
                item_idx,
                parent_qid,
                topk,
                len(instruction or ""),
            )
            if timing_acc is not None:
                timing_acc["retrieval_items"] += 1

            retrieval_start = time()
            try:
                try:
                    if hasattr(self.retriever, "asearch"):
                        retrieval_results = await self.retriever.asearch(
                            instruction,
                            num=topk,
                            return_score=False,
                        )
                    else:
                        # 如果没有异步接口，在线程池中运行同步版本
                        loop = asyncio.get_running_loop()
                        retrieval_results = await loop.run_in_executor(
                            None,
                            self.retriever.search,
                            instruction,
                            topk,
                            False,
                        )
                except Exception as exc:
                    # 第一次检索失败，打印错误并等待后重试
                    logger.warning(
                        "APGPipeline retrieval item {} failed once: {}. Retry after {}s.",
                        item_idx,
                        exc,
                        api_timeout * 3,
                    )
                    await asyncio.sleep(api_timeout * 3)

                    # 重试一次
                    try:
                        if hasattr(self.retriever, "asearch"):
                            retrieval_results = await self.retriever.asearch(
                                instruction,
                                num=topk,
                                return_score=False,
                            )
                        else:
                            # 如果没有异步接口，在线程池中运行同步版本
                            loop = asyncio.get_running_loop()
                            retrieval_results = await loop.run_in_executor(
                                None,
                                self.retriever.search,
                                instruction,
                                topk,
                                False,
                            )
                    except Exception as retry_exc:
                        # 重试还是失败，抛出异常
                        raise RuntimeError(
                            f"[APGPipeline] (async) 检索重试后仍然失败，"
                            f"question={instruction!r}, topk={topk}, "
                            f"first_error={exc}, retry_error={retry_exc}"
                        ) from retry_exc
            finally:
                if timing_acc is not None:
                    timing_acc["retrieval_api_sec"] += max(0.0, time() - retrieval_start)

            # 检查检索结果是否为空（认为是异常情况）
            if not retrieval_results:
                raise RuntimeError(
                    f"[APGPipeline] (async) Retriever 返回空结果，可能存在检索服务异常，"
                    f"question={instruction!r}, topk={topk}"
                )
            logger.info(
                "APGPipeline retrieval item {} got {} results.",
                item_idx,
                len(retrieval_results),
            )

            # 记录检索输入输出
            if recorder is not None:
                item_record["retrieval"] = {
                    "input": {
                        "query": instruction,
                        "topk": topk,
                    },
                    "output": retrieval_results,
                }

            # 3) 检索结果进行句子过滤（仅在 use_sentence_filter 为 True 时执行）
            if retrieval_results and self.use_sentence_filter:
                base_config_dict = dict(self.config.final_config)
                filter_start = time()

                # 使用服务进行句子过滤（客户端会在首次使用时自动连接）
                retrieval_results = (
                    await self.sentence_rerank_client.filter_retrieval_results(
                        question=instruction,
                        retrieval_results=retrieval_results,
                        config=base_config_dict,
                    )
                )
                if timing_acc is not None:
                    timing_acc["sentence_filter_sec"] += max(0.0, time() - filter_start)
                    timing_acc["sentence_filter_items"] += 1

                # 句子重排返回结果为空也视为异常
                if not retrieval_results:
                    raise RuntimeError(
                        "[APGPipeline] (async) SentenceRerankClient 返回空结果，"
                        f"question={instruction!r}"
                    )

                # 更新 recorder 中的过滤后结果
                if recorder is not None:
                    item_record["retrieval"]["output_filtered"] = retrieval_results

            # 4) 使用 refiner 进行精炼（异步版本）
            refined_text = ""
            if retrieval_results:
                refiner_recorder = {}
                refiner_start = time()
                refined_text = await self.refiner_module.refine_async(
                    question=instruction,
                    retrieval_result=retrieval_results,
                    recorder=refiner_recorder if recorder is not None else None,
                )
                if timing_acc is not None:
                    timing_acc["refiner_sec"] += max(0.0, time() - refiner_start)
                    timing_acc["refiner_items"] += 1

                # 记录 refiner 输入输出
                if recorder is not None:
                    item_record["refiner"] = refiner_recorder

            if isinstance(refined_text, str) and refined_text.strip().lower() != "none":
                retrieval_node.result = refined_text
            else:
                retrieval_node.result = "No useful evidence found."
            logger.info(
                "APGPipeline retrieval item {} completed (refined_text_len={}).",
                item_idx,
                len(retrieval_node.result or ""),
            )

            touched_parent_ids.add(parent_qid)
            
            
            # # 临时的实验设置，不要句子过滤和refiner 直接把检索结果拼接传入refined_text，以及给到对于的retrieval_node
            # refined_text = "\n\n".join([result["contents"] for result in retrieval_results])
            # retrieval_node.result = refined_text
            

        # 并发处理所有检索 item，但每个任务之间延迟1秒启动
        tasks = []
        for idx, item in enumerate(items):
            if idx > 0:  # 第一个任务不需要延迟
                await asyncio.sleep(0.05)
            task = asyncio.create_task(_handle_single_item(item, idx))
            tasks.append(task)

        # 等待所有检索任务完成
        await asyncio.gather(*tasks)

        # 按顺序整理 item 记录
        if recorder is not None:
            item_records.sort(key=lambda x: x[0])
            recorder["retrieval"]["items"] = [record for _, record in item_records]

        # 4) 对所有涉及到的父问题结点并发执行 retrieve_node_reason_async
        # 这个环节很关键，其产出的result对于规划图的下一次动作有着指导作用
        reason_tasks = []
        reason_recorders = []
        async def _run_reason_task(qnode: Node, reason_recorder: Dict[str, Any]):
            reason_start = time()
            await self.reasoning_module.retrieve_node_reason_async(
                graph,
                qnode,
                recorder=reason_recorder if recorder is not None else None,
            )
            if timing_acc is not None:
                timing_acc["retrieve_node_reason_sec"] += max(0.0, time() - reason_start)
                timing_acc["retrieve_node_reason_items"] += 1

        for qid in sorted(touched_parent_ids):
            qnode = graph.get_node(qid)
            if qnode is not None and qnode.node_type == "Question":
                reason_recorder = {}
                reason_recorders.append(reason_recorder)
                task = asyncio.create_task(
                    _run_reason_task(qnode, reason_recorder)
                )
                reason_tasks.append(task)

        # 等待所有推理任务完成
        if reason_tasks:
            await asyncio.gather(*reason_tasks)
            if recorder is not None:
                recorder["retrieval"]["retrieve_node_reason"] = reason_recorders
            logger.info(
                "APGPipeline retrieval reason phase completed for {} parent question nodes.",
                len(reason_tasks),
            )

        # 检查并终止过多检索的结点
        # 检查touched_parent_ids：如果问题节点关联的检索节点数量超过阈值，则终止该节点
        for qid in sorted(touched_parent_ids):
            qnode = graph.get_node(qid)
            if qnode is not None and qnode.node_type == "Question":
                terminated_ids = graph.check_and_terminate_question_nodes(
                    question_node=qnode, threshold=5
                )

                # 对被终止的节点，更新其 result 字段，添加终止说明
                for terminated_id in terminated_ids:
                    terminated_node = graph.get_node(terminated_id)
                    if terminated_node is not None:
                        termination_note = "\n\nNote: This node has performed too many retrievals but still cannot be resolved, so the reasoning is terminated. Please try generating new questions to solve this problem."
                        if terminated_node.result:
                            terminated_node.result = (
                                terminated_node.result + termination_note
                            )
                        else:
                            terminated_node.result = termination_note.strip()
        logger.info(
            "APGPipeline retrieval action finished (touched_parent_nodes={}).",
            len(touched_parent_ids),
        )

    # 回答动作(内含refiner + reasoning)
    def _execute_answer_action(
        self,
        graph: Graph,
        items: List[Dict[str, Any]],
        *,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        回答动作（同步版本）：
        - 不产生新结点，仅根据 target_node_id 找到对应问题结点，
          调用 reasoning_module.answer_query_node 直接更新其 result。

        如果提供了 recorder，会记录完整的回答过程。
        """
        if recorder is not None:
            recorder["answer"] = {
                "items": [],
            }

        for item in items:
            target_ids = item.get("target_node_id", []) or []

            item_record = {
                "target_node_id": target_ids,
                "answer_query_node": [],
            }
            if recorder is not None:
                recorder["answer"]["items"].append(item_record)

            for tid in target_ids:
                qnode = graph.get_node(tid)
                if qnode is not None and qnode.node_type == "Question":
                    answer_recorder = {}
                    self.reasoning_module.answer_query_node(
                        graph,
                        qnode,
                        recorder=answer_recorder if recorder is not None else None,
                    )
                    if recorder is not None:
                        item_record["answer_query_node"].append(answer_recorder)

    async def _execute_answer_action_async(
        self,
        graph: Graph,
        items: List[Dict[str, Any]],
        *,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        回答动作（异步版本）：
        - 不产生新结点，仅根据 target_node_id 找到对应问题结点，
          调用 reasoning_module.answer_query_node_async 直接更新其 result。

        如果提供了 recorder，会记录完整的回答过程。
        """
        logger.info("APGPipeline answer action started (items={}).", len(items or []))
        if recorder is not None:
            recorder["answer"] = {
                "items": [],
            }

        async def _handle_item(
            item: Dict[str, Any], item_record: Optional[Dict[str, Any]]
        ):
            target_ids = item.get("target_node_id", []) or []

            answer_recorders = []
            for tid in target_ids:
                qnode = graph.get_node(tid)
                if qnode is not None and qnode.node_type == "Question":
                    answer_recorder = {}
                    answer_recorders.append(answer_recorder)
                    await self.reasoning_module.answer_query_node_async(
                        graph,
                        qnode,
                        recorder=answer_recorder if recorder is not None else None,
                    )

            if recorder is not None and item_record is not None:
                item_record["answer_query_node"] = answer_recorders

        item_records = []
        tasks = []
        for item in items:
            target_ids = item.get("target_node_id", []) or []
            item_record = {
                "target_node_id": target_ids,
                "answer_query_node": [],
            }
            if recorder is not None:
                recorder["answer"]["items"].append(item_record)
                item_records.append(item_record)
            else:
                item_records.append(None)

            tasks.append(asyncio.create_task(_handle_item(item, item_records[-1])))

        if tasks:
            await asyncio.gather(*tasks)
        logger.info("APGPipeline answer action finished.")

    # ------------------------------------------------------------------ #
    # 单问处理主流程
    # ------------------------------------------------------------------ #
    def answer(
        self,
        question: str,
        *,
        return_details: bool = False,
        use_visualizer: Optional[bool] = None,
    ):
        """Public sync entry for external callers."""
        answer, graph_json, recorder = self._process_single_question(
            question, use_visualizer=use_visualizer
        )
        if return_details:
            return answer, graph_json, recorder
        return answer

    async def answer_async(
        self,
        question: str,
        *,
        return_details: bool = False,
        use_visualizer: Optional[bool] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
    ):
        """Public async entry for external callers."""
        answer, graph_json, recorder, timings = await self._process_single_question_async(
            question,
            use_visualizer=use_visualizer,
            progress_callback=progress_callback,
        )
        if return_details:
            return answer, graph_json, recorder, timings
        return answer

    # 纯异步版本的单问处理主流程
    async def _process_single_question_async(
        self,
        question: str,
        *,
        use_visualizer: Optional[bool] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], Awaitable[None]]] = None,
    ) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
        """
        新的迭代推理流程（异步版本）：
        1. 用一个 Question 结点初始化图；
        2. 每轮调用 planning_module.get_next_action_async(graph) 得到一个动作；
        3. 根据动作类型更新图、执行检索/推理（其中涉及 LLM / 检索等网络 I/O 的步骤均为 async）；
        4. 遇到 stop 或迭代上限时，用 graph_reason_async 做最终总结。
        """
        process_start = time()
        logger.info(
            "APGPipeline async process started (question_len={}, max_iterations={}).",
            len(question or ""),
            self.max_iterations,
        )
        if use_visualizer is None:
            use_visualizer = (
                self.visualizer is not None
                and self._visualizer_enabled
                and not self._visualizer_blocked
            )
        active_visualizer = self.visualizer if use_visualizer else None

        graph = Graph()
        # 初始化根问题结点，显式命名为 q1 方便对齐提示词习惯
        root = graph.add_question_node(
            instruction=question,
            parent_ids=None,
            node_id="q0",
            visualizer=active_visualizer,
        )
        self._update_visualizer(graph, visualizer=active_visualizer)

        # 过程记录：记录每一轮的各个模块输入输出
        recorder = []

        # 用于记录graph_reason和concise_answer的recorder
        final_recorder: Dict[str, Any] = {
            "graph_reason": None,
            "concise_answer": None,
        }

        # 统一的计时监测
        timer_manager = TimerManager()
        timer_manager.start_total()
        planning_timer = timer_manager.get_timer(
            "planning",
            print_format="self.planning_module.get_next_action_async Done! (耗时: {elapsed:.3f}秒)",
        )
        retrieval_timer = timer_manager.get_timer(
            "retrieval",
            print_format="self._execute_retrieve_action_async Done! (耗时: {elapsed:.3f}秒)",
        )
        answer_timer = timer_manager.get_timer(
            "answer",
            print_format="self._execute_answer_action_async Done! (耗时: {elapsed:.3f}秒)",
        )
        graph_reason_timer = timer_manager.get_timer(
            "graph_reason",
            print_format="self.reasoning_module.graph_reason_async Done! (耗时: {elapsed:.3f}秒)",
        )
        timing_acc: Dict[str, Any] = {
            "retrieval_api_sec": 0.0,
            "sentence_filter_sec": 0.0,
            "refiner_sec": 0.0,
            "retrieve_node_reason_sec": 0.0,
            "retrieval_items": 0,
            "sentence_filter_items": 0,
            "refiner_items": 0,
            "retrieve_node_reason_items": 0,
        }
        iterations_executed = 0

        for iter_num in range(1, self.max_iterations + 1):
            iterations_executed += 1
            # 每轮迭代创建一个新的记录字典
            iter_recorder: Dict[str, Any] = {
                "iter_num": iter_num,
                "planning": None,
                "retrieval": None,
                "answer": None,
                "query": None,
            }
            recorder.append(iter_recorder)

            async with planning_timer.async_context():
                action = await self.planning_module.get_next_action_async(
                    graph, recorder=iter_recorder
                )

            action_type = action.get("type", "stop").lower()
            items: List[Dict[str, Any]] = action.get("items", []) or []
            logger.info(
                "APGPipeline iter {} action={} items={}.",
                iter_num,
                action_type,
                len(items),
            )

            # 如果无法解析，则提示print下
            if items == [-1]:
                if iter_recorder.get("planning") and iter_recorder["planning"].get(
                    "output"
                ):
                    logger.warning(
                        "APGPipeline iter {} failed to parse planning output: {}",
                        iter_num,
                        iter_recorder["planning"]["output"].get("raw_output", ""),
                    )
                    if progress_callback is not None:
                        await progress_callback(
                            self._build_progress_snapshot(
                                iter_num=iter_num,
                                action_type="parse_error",
                                items_count=0,
                                graph=graph,
                                iter_recorder=iter_recorder,
                            )
                        )
                continue

            # 不能在graph的add_question_node或add_retrieval_node时更新，因为那时结点信息还不完整
            if action_type.lower() == "query":
                # query动作不需要记录LLM调用（只是添加节点）
                self._execute_query_action(graph, items, visualizer=active_visualizer)
                self._update_visualizer(graph, visualizer=active_visualizer)
                if progress_callback is not None:
                    await progress_callback(
                        self._build_progress_snapshot(
                            iter_num=iter_num,
                            action_type="query",
                            items_count=len(items),
                            graph=graph,
                            iter_recorder=iter_recorder,
                        )
                    )
                continue

            if action_type.lower() == "retrieval":
                async with retrieval_timer.async_context():
                    await self._execute_retrieve_action_async(
                        graph,
                        items,
                        visualizer=active_visualizer,
                        recorder=iter_recorder,
                        timing_acc=timing_acc,
                    )
                self._update_visualizer(graph, visualizer=active_visualizer)
                if progress_callback is not None:
                    await progress_callback(
                        self._build_progress_snapshot(
                            iter_num=iter_num,
                            action_type="retrieval",
                            items_count=len(items),
                            graph=graph,
                            iter_recorder=iter_recorder,
                        )
                    )
                continue

            if action_type.lower() == "answer":
                async with answer_timer.async_context():
                    await self._execute_answer_action_async(
                        graph, items, recorder=iter_recorder
                    )
                self._update_visualizer(graph)
                if progress_callback is not None:
                    await progress_callback(
                        self._build_progress_snapshot(
                            iter_num=iter_num,
                            action_type="answer",
                            items_count=len(items),
                            graph=graph,
                            iter_recorder=iter_recorder,
                        )
                    )
                continue

            if action_type.lower() == "stop":
                logger.info("APGPipeline iter {} received stop action.", iter_num)
                if progress_callback is not None:
                    await progress_callback(
                        self._build_progress_snapshot(
                            iter_num=iter_num,
                            action_type="stop",
                            items_count=len(items),
                            graph=graph,
                            iter_recorder=iter_recorder,
                        )
                    )
                break

        # 停止后，进行一次全图总结（异步）
        logger.info("APGPipeline entering final graph_reason phase.")
        async with graph_reason_timer.async_context():
            final_answer = await self.reasoning_module.graph_reason_async(
                graph, recorder=final_recorder
            )
        if progress_callback is not None:
            await progress_callback(
                self._build_progress_snapshot(
                    iter_num="final",
                    action_type="final",
                    items_count=0,
                    graph=graph,
                    iter_recorder=None,
                )
            )

        # 如果需要，提取简短答案
        # 当前按产品要求关闭“精简回答提取”，直接返回 graph_reason 的最终结论。
        # if self.use_concise_answer:
        #     extract_timer = Timer(
        #         "self.reasoning_module.extract_concise_answer_async",
        #         print_format="{name} Done! (耗时: {elapsed:.3f}秒)",
        #     )
        #     async with extract_timer.async_context():
        #         concise_answer = (
        #             await self.reasoning_module.extract_concise_answer_async(
        #                 question, final_answer, recorder=final_recorder
        #             )
        #         )
        #     return_answer = concise_answer
        #     logger.info(
        #         "APGPipeline concise answer extracted (len={}).",
        #         len(concise_answer or ""),
        #     )
        # else:
        #     return_answer = final_answer
        return_answer = final_answer

        # 打印各模块累计时间和总时间
        # timer_manager.print_summary()

        # 保底：也把最终答案写回根问题结果，方便后续可视化查看（使用 final_answer）
        if isinstance(root, Node):
            root.result = final_answer
        self._update_visualizer(graph, visualizer=active_visualizer)

        # 合并最终记录到recorder列表的最后
        if (
            final_recorder.get("graph_reason") is not None
            or final_recorder.get("concise_answer") is not None
        ):
            final_iter_recorder: Dict[str, Any] = {
                "iter_num": "final",
                "planning": None,
                "retrieval": None,
                "answer": None,
                "query": None,
                "graph_reason": final_recorder.get("graph_reason"),
                "concise_answer": final_recorder.get("concise_answer"),
            }
            recorder.append(final_iter_recorder)

        logger.info(
            "APGPipeline async process finished in {:.2f}s (answer_len={}, recorder_steps={}).",
            time() - process_start,
            len(return_answer or ""),
            len(recorder),
        )
        module_times = dict(timer_manager.module_times)
        timings = {
            "total_sec": round(time() - process_start, 3),
            "planning_sec": round(module_times.get("planning", 0.0), 3),
            "retrieval_sec": round(module_times.get("retrieval", 0.0), 3),
            "answer_sec": round(module_times.get("answer", 0.0), 3),
            "graph_reason_sec": round(module_times.get("graph_reason", 0.0), 3),
            "retrieval_api_sec": round(timing_acc.get("retrieval_api_sec", 0.0), 3),
            "sentence_filter_sec": round(timing_acc.get("sentence_filter_sec", 0.0), 3),
            "refiner_sec": round(timing_acc.get("refiner_sec", 0.0), 3),
            "retrieve_node_reason_sec": round(timing_acc.get("retrieve_node_reason_sec", 0.0), 3),
            "iterations": iterations_executed,
            "retrieval_items": timing_acc.get("retrieval_items", 0),
            "sentence_filter_items": timing_acc.get("sentence_filter_items", 0),
            "refiner_items": timing_acc.get("refiner_items", 0),
            "retrieve_node_reason_items": timing_acc.get("retrieve_node_reason_items", 0),
            "use_sentence_filter": bool(self.use_sentence_filter),
        }
        return return_answer, graph.to_json(), recorder, timings

    # 纯同步版本的单问处理主流程
    def _process_single_question(
        self,
        question: str,
        *,
        use_visualizer: Optional[bool] = None,
    ) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
        """
        新的迭代推理流程（同步版本）：
        1. 用一个 Question 结点初始化图；
        2. 每轮调用 planning_module.get_next_action(graph) 得到一个动作；
        3. 根据动作类型更新图、执行检索/推理（全部使用同步方法）；
        4. 遇到 stop 或迭代上限时，用 graph_reason 做最终总结。
        """
        if use_visualizer is None:
            use_visualizer = (
                self.visualizer is not None
                and self._visualizer_enabled
                and not self._visualizer_blocked
            )
        active_visualizer = self.visualizer if use_visualizer else None

        graph = Graph()
        # 初始化根问题结点，显式命名为 q1 方便对齐提示词习惯
        root = graph.add_question_node(
            instruction=question,
            parent_ids=None,
            node_id="q0",
            visualizer=active_visualizer,
        )
        self._update_visualizer(graph, visualizer=active_visualizer)

        # 过程记录：记录每一轮的各个模块输入输出
        recorder = []

        # 用于记录graph_reason和concise_answer的recorder
        final_recorder: Dict[str, Any] = {
            "graph_reason": None,
            "concise_answer": None,
        }

        # 统一的计时监测
        timer_manager = TimerManager()
        timer_manager.start_total()
        planning_timer = timer_manager.get_timer(
            "planning",
            print_format="self.planning_module.get_next_action Done! (耗时: {elapsed:.3f}秒)",
        )
        query_timer = timer_manager.get_timer(
            "query",
            print_format="self._execute_query_action Done! (耗时: {elapsed:.3f}秒)",
        )
        retrieval_timer = timer_manager.get_timer(
            "retrieval",
            print_format="self._execute_retrieve_action (include refine) Done! (耗时: {elapsed:.3f}秒)",
        )
        answer_timer = timer_manager.get_timer(
            "answer",
            print_format="self._execute_answer_action Done! (耗时: {elapsed:.3f}秒)",
        )
        graph_reason_timer = timer_manager.get_timer(
            "graph_reason",
            print_format="self.reasoning_module.graph_reason Done! (耗时: {elapsed:.3f}秒)",
        )

        for iter_num in range(1, self.max_iterations + 1):
            # 每轮迭代创建一个新的记录字典
            iter_recorder: Dict[str, Any] = {
                "iter_num": iter_num,
                "planning": None,
                "retrieval": None,
                "answer": None,
                "query": None,
            }
            recorder.append(iter_recorder)

            with planning_timer:
                action = self.planning_module.get_next_action(
                    graph, recorder=iter_recorder
                )

            action_type = action.get("type", "stop").lower()
            items: List[Dict[str, Any]] = action.get("items", []) or []

            # 如果无法解析，则抛出错误
            if items == [-1]:
                if iter_recorder.get("planning") and iter_recorder["planning"].get(
                    "output"
                ):
                    print(
                        f"Failed to parse LLM output: {iter_recorder['planning']['output'].get('raw_output', '')}"
                    )
                continue

            print(f"action_type: {action_type}")

            if action_type.lower() == "query":
                # query动作不需要记录LLM调用（只是添加节点）
                with query_timer:
                    self._execute_query_action(
                        graph, items, visualizer=active_visualizer
                    )
                self._update_visualizer(graph, visualizer=active_visualizer)
                continue

            if action_type.lower() == "retrieval":
                with retrieval_timer:
                    self._execute_retrieve_action(
                        graph,
                        items,
                        visualizer=active_visualizer,
                        recorder=iter_recorder,
                    )
                self._update_visualizer(graph, visualizer=active_visualizer)
                continue

            if action_type.lower() == "answer":
                with answer_timer:
                    self._execute_answer_action(graph, items, recorder=iter_recorder)
                self._update_visualizer(graph)
                continue

            if action_type.lower() == "stop":
                break

        # 停止后，进行一次全图总结（同步）
        with graph_reason_timer:
            final_answer = self.reasoning_module.graph_reason(
                graph, recorder=final_recorder
            )

        # 如果需要，提取简短答案
        # 当前按产品要求关闭“精简回答提取”，直接返回 graph_reason 的最终结论。
        # if self.use_concise_answer:
        #     extract_timer = Timer(
        #         "self.reasoning_module.extract_concise_answer",
        #         print_format="{name} Done! (耗时: {elapsed:.3f}秒)",
        #     )
        #     with extract_timer:
        #         concise_answer = self.reasoning_module.extract_concise_answer(
        #             question, final_answer, recorder=final_recorder
        #         )
        #     return_answer = concise_answer
        # else:
        #     return_answer = final_answer
        return_answer = final_answer

        # 打印各模块累计时间和总时间
        timer_manager.print_summary()

        # 保底：也把最终答案写回根问题结果，方便后续可视化查看（使用 final_answer）
        if isinstance(root, Node):
            root.result = final_answer
            root.status = "completed"
        self._update_visualizer(graph, visualizer=active_visualizer)

        # 合并最终记录到recorder列表的最后
        if (
            final_recorder.get("graph_reason") is not None
            or final_recorder.get("concise_answer") is not None
        ):
            final_iter_recorder: Dict[str, Any] = {
                "iter_num": "final",
                "planning": None,
                "retrieval": None,
                "answer": None,
                "query": None,
                "graph_reason": final_recorder.get("graph_reason"),
                "concise_answer": final_recorder.get("concise_answer"),
            }
            recorder.append(final_iter_recorder)

        return return_answer, graph.to_json(), recorder

    # ------------------------------------------------------------------ #
    # 批量处理数据集的主流程
    # ------------------------------------------------------------------ #

    # 纯异步版本的批量处理数据集的主流程
    async def run_async(self, dataset, do_eval=True, pred_process_fun=None):
        """
        批量处理数据集的异步主入口，使用 asyncio 并发执行 `_process_single_question_async`。
        每处理完一个批次就保存一次（保持全局并发控制）。
        """
        questions = dataset.question
        total = len(questions)
        if total == 0:
            return dataset

        # 获取start_index配置，从第几个样本开始处理
        start_index = int(self.config.get("start_index", 0))
        if start_index < 0:
            start_index = 0
        if start_index >= total:
            print(
                f"Warning: start_index ({start_index}) >= total ({total}), no samples will be processed"
            )
            return dataset

        # 前面的样本保留原数据，不处理
        if start_index > 0:
            print(f"Skipping first {start_index} samples, preserving original data")

        batch_size = int(self.config.get("pipeline_batch_size", 1)) or 1
        process_count = total - start_index
        print(
            f"Processing {process_count} questions (from index {start_index} to {total-1}) with batch size {batch_size}"
        )

        # 从config获取保存路径
        save_dir = self.config.get("save_dir", "")
        save_path = os.path.join(save_dir, "intermediate_data.json")

        prev_block_state = self._visualizer_blocked
        self._visualizer_blocked = True

        completed = 0
        start_time = time()

        # 跟踪每个批次的完成数量
        batch_completion = {}  # {batch_id: completed_count}
        num_batches = (process_count + batch_size - 1) // batch_size

        try:
            # 一次性创建所有任务，然后按 batch_size 控制并发度，Semaphore的作用类似于线程池
            # 即：一个 batch_size 里任意一个任务完成就可以开始新的任务，而不是等一个完整的 batch_size 全部任务完成才开始下一个 batch_size。
            semaphore = asyncio.Semaphore(batch_size)

            async def _wrapped_task(idx: int, q: str):
                async with semaphore:
                    return idx, await self._process_single_question_async(
                        q, use_visualizer=False
                    )

            # 只处理从start_index开始的样本
            tasks = [
                asyncio.create_task(_wrapped_task(idx, question))
                for idx, question in enumerate(questions)
                if idx >= start_index
            ]

            with tqdm(
                total=process_count, desc="APG pipeline (async)", unit="q"
            ) as pbar:
                for coro in asyncio.as_completed(tasks):
                    idx, (answer, graph_json, recorder) = await coro

                    # 直接更新 dataset（而不是先存到列表）
                    dataset.data[idx].update_output("pred", answer)
                    dataset.data[idx].update_output("full_graph_json", graph_json)
                    dataset.data[idx].update_output("recorder", recorder)

                    # 更新批次完成计数（相对于start_index的批次）
                    relative_idx = idx - start_index
                    batch_id = relative_idx // batch_size
                    batch_completion[batch_id] = batch_completion.get(batch_id, 0) + 1

                    # 检查该批次是否全部完成
                    batch_start = start_index + batch_id * batch_size
                    batch_end = min(batch_start + batch_size, total)
                    batch_total = batch_end - batch_start

                    if batch_completion[batch_id] == batch_total:
                        # 该批次全部完成，保存一次
                        dataset.save(save_path)
                        print(f"Batch {batch_id + 1}/{num_batches} completed and saved")

                    completed += 1
                    elapsed = time() - start_time
                    avg_time = elapsed / completed if completed else 0.0
                    remaining = process_count - completed
                    eta = avg_time * remaining

                    pbar.set_postfix(
                        {
                            "elapsed_s": f"{elapsed:.1f}",  # 已用时间
                            "eta_s": f"{eta:.1f}",  # 预计剩余时间
                        }
                    )
                    pbar.update(1)
        finally:
            self._visualizer_blocked = prev_block_state

        # 最终评估（如果需要）
        if do_eval:
            dataset = self.evaluate(
                dataset, do_eval=do_eval, pred_process_fun=pred_process_fun
            )
            # 评估后再次保存
            dataset.save(save_path)

        print(f"Final results saved to: {save_path}")
        return dataset

    # 纯同步版本的批量处理数据集的主流程
    def run_serial(self, dataset, do_eval=True, pred_process_fun=None):
        """
        串行处理数据集，按批次处理，每处理完一个批次就保存一次（纯同步版本）。

        参数:
            dataset: 数据集对象
            do_eval: 是否进行评估
            pred_process_fun: 预测结果处理函数

        返回:
            处理完成的数据集
        """
        questions = dataset.question
        total = len(questions)
        if total == 0:
            return dataset

        # 获取start_index配置，从第几个样本开始处理
        start_index = int(self.config.get("start_index", 0))
        if start_index < 0:
            start_index = 0
        if start_index >= total:
            print(
                f"Warning: start_index ({start_index}) >= total ({total}), no samples will be processed"
            )
            return dataset

        # 前面的样本保留原数据，不处理
        if start_index > 0:
            print(f"Skipping first {start_index} samples, preserving original data")

        batch_size = int(self.config.get("pipeline_batch_size", 1)) or 1
        process_count = total - start_index
        print(
            f"Processing {process_count} questions (from index {start_index} to {total-1}) serially with batch size {batch_size}"
        )

        # 从config获取保存路径
        save_dir = self.config.get("save_dir", "")
        save_path = os.path.join(save_dir, "intermediate_data.json")

        prev_block_state = self._visualizer_blocked
        self._visualizer_blocked = True

        completed = 0
        start_time = time()

        # 记录下总的处理时间
        total_time = 0

        try:
            with tqdm(
                total=process_count, desc="APG pipeline (serial)", unit="q"
            ) as pbar:
                # 按批次处理，从start_index开始
                for batch_start in range(start_index, total, batch_size):
                    batch_end = min(batch_start + batch_size, total)
                    batch_questions = questions[batch_start:batch_end]

                    # 处理当前批次
                    for idx_in_batch, question in enumerate(batch_questions):
                        global_idx = batch_start + idx_in_batch

                        # 记录下每次的时间 输出为分钟
                        single_question_timer = Timer(
                            "single_question", auto_print=False
                        )

                        with single_question_timer:
                            # 处理单个问题（使用同步版本）
                            answer, graph_json, recorder = (
                                self._process_single_question(
                                    question, use_visualizer=False
                                )
                            )

                        time_taken_single = single_question_timer.get_elapsed()
                        total_time += time_taken_single
                        print(
                            f"Time taken for single question: {time_taken_single/60:.3f} minutes"
                        )

                        # 直接更新当前 item 的 output
                        dataset.data[global_idx].update_output("pred", answer)
                        dataset.data[global_idx].update_output(
                            "full_graph_json", graph_json
                        )
                        dataset.data[global_idx].update_output("recorder", recorder)

                        completed += 1
                        elapsed = time() - start_time
                        avg_time = elapsed / completed if completed else 0.0
                        remaining = total - completed
                        eta = avg_time * remaining

                        relative_batch_start = batch_start - start_index
                        relative_total = total - start_index
                        batch_num = (relative_batch_start // batch_size) + 1
                        total_batches = ((relative_total - 1) // batch_size) + 1

                        pbar.set_postfix(
                            {
                                "elapsed_s": f"{elapsed:.1f}",
                                "eta_s": f"{eta:.1f}",
                                "batch": f"{batch_num}/{total_batches}",
                            }
                        )
                        pbar.update(1)

                    # 每处理完一个批次就保存一次
                    dataset.save(save_path)
        finally:
            self._visualizer_blocked = prev_block_state

        print(f"Total time taken: {total_time/60:.3f} minutes")

        # 最终评估（如果需要）
        if do_eval:
            dataset = self.evaluate(
                dataset, do_eval=do_eval, pred_process_fun=pred_process_fun
            )
            # 评估后再次保存
            dataset.save(save_path)

        print(f"Final results saved to: {save_path}")
        return dataset


# ---------------------------------------------------------------------- #
# 一个简单的 main，用于手动测试新 pipeline 的单问流程
# ---------------------------------------------------------------------- #
def main_test_single(
    mode: str = "test",
    max_iterations: int = 15,
    yaml_config_path=None,
    env_config_path=None,
    upper_config_dict=None,
) -> None:
    """
    简单测试入口：模仿原 apg_ppl.exp_demo 的配置加载方式，
    仅跑一轮 _process_single_question 以验证新框架能跑通。
    """
    from pathlib import Path

    root = Path("E:/Study/APG_RAG/apg_ppl")
    yaml_config_path = yaml_config_path or (root / "my_config.yaml")
    env_config_path = env_config_path or (root / ".env")

    # temp
    from apg_ppl.exp import build_config

    config = build_config(
        mode=mode,
        yaml_config_path=yaml_config_path,
        env_config_path=env_config_path,
        upper_config_dict=upper_config_dict,
    )

    prompt_template = None
    if config.get("framework") == "openai":
        prompt_template = OpenAI_API_PromptTemplate(config)
        print("Using OpenAI_API_PromptTemplate for OpenAI framework")

    pipeline = APGPipeline_Simple(
        config=config,
        prompt_template=prompt_template,
        max_iterations=max_iterations,
        enable_visualizer=True,
    )

    # Which actor does American Beauty and American Beauty have in common?
    # Black Book starred the actress and writer of what heritage?
    question = "In what year was the university where Sergei Aleksandrovich Tokarev was a professor founded?"
    answer, full_graph_json, recorder = pipeline._process_single_question(question)
    print("Final answer:\n", answer)


if __name__ == "__main__":
    main_test_single()
