from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from apg_ppl.src.module.graph import Graph
from apg_ppl.utils.utils import run_generator_single, run_generator_single_async
from ..utils.flashrag_utils import get_generator


class PlanningModule:
    """
    新规划模块：
    - 不再直接生成结点，而是生成“动作”字典：
        * type: query / retrieve / answer / stop
        * items: 针对该动作的一组子指令
    - 结点的具体构造由 pipeline 在执行动作时完成。
    """

    def __init__(self, config, generator, prompt_template) -> None:
        self.config = config
        self.generator = generator
        self.prompt_template = prompt_template
        
        # 初始化 inner generator，用于修复 LLM 输出时出现内容审核错误的情况
        self._initialize_inner_generator()

    # ------------------------------------------------------------------ #
    # 提示词构造
    # ------------------------------------------------------------------ #
    def _build_graph_state_block(self, graph: Graph) -> str:
        # return graph.graph_to_prompt_poto(include_retrieval_instruction=True, include_retrieval_result=True)
        return graph.graph_to_prompt_poto()


    def _action_schema_block(self) -> str:
        """
        参照《框架重构.md》中给出的四个动作示例，严格约束输出格式：
        - 每轮只允许生成 **一种动作**，并且必须用对应标签整体包裹：
          <query>...</query> 或 <retrieve>...</retrieve> 或 <answer>...</answer> 或 <stop></stop>
        - 其中：
          * query：生成多个 **原子级、单跳** 子问题；
          * retrieve：可生成多个并行检索查询，但它们的 parent_node_id 必须是同一个问题结点；
          * answer：仅给已有问题结点写入 result，不产生新结点；
          * stop：停止并交给总结模块。
        """
        return (
            "## Action Format:\n\n"
            "Output EXACTLY ONE action tag per turn. Each action can encapsulate multiple instructions of the same type using a list.\n\n"
            "1) QUESTION ACTION (<query>): Generate one or more ATOMIC, single-hop sub-questions.\n"
            "   Each sub-question focuses on a single aspect. Use parent_node_id to connect nodes, representing parallel relationships or logical reasoning sequences.\n"
            "Example:\n"
            "<query>\n"
            "{\n"
            "  \"items\": [\n"
            "    {\n"
            '      \"instruction\": \"What is the birth year of the author?\",\n'
            '      \"parent_node_id\": [\"q0\"]\n'
            "    },\n"
            "    {\n"
            '      \"instruction\": \"In which city was the author born?\",\n'
            '      \"parent_node_id\": [\"q0\"]\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "</query>\n\n"
            "2) RETRIEVAL ACTION (<retrieval>): Generate one or more fine-grained retrieval queries for the problem of a specific node.\n"
            "   Each query retrieves specific sub-aspects, and queries can have some overlap.\n"
            "Example:\n"
            "<retrieval>\n"
            "{\n"
            "  \"items\": [\n"
            "    {\n"
            '      \"instruction\": \"Retrieve passages about A.\",\n'
            '      \"parent_node_id\": [\"q1\"]\n'
            "    },\n"
            "    {\n"
            '      \"instruction\": \"Retrieve passages about B.\",\n'
            '      \"parent_node_id\": [\"q1\"]\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "</retrieval>\n\n"
            "3) ANSWER ACTION (<answer>): For question nodes that are currently in \"processing\" status and can be directly answered based on node context.\n"
            "   Note: Question nodes with \"terminated\" or \"completed\" status do not need <answer> actions, as they have already been processed.\n"
            "Example:\n"
            "<answer>\n"
            "{\n"
            "  \"items\": [\n"
            "    {\n"
            '      \"target_node_id\": [\"q3\"]\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "</answer>\n\n"
            "4) STOP ACTION (<stop>): Stop planning and proceed to final summarization.\n"
            "Example:\n"
            "<stop></stop>\n\n"
            "IMPORTANT: Output exactly one tag. JSON must be valid with no comments.\n"
        )

    def generate_planing_prompt(self, graph: Graph) -> str:
        """
        使用新的 graph_query_to_prompt 构造规划提示词。
        """
        P_plan_role = (
            "## Role\n\n"
            "You are a planning agent in a multi-step RAG system.\n"
            "At each step, observe the entire question graph and decide the next action.\n"
        )

        P_action_schema = self._action_schema_block()
        
        P_guidelines = (
            "## Action Guidelines:\n\n"
            "1. When question node Q is in \"processing\" status and has an EMPTY result, there are two options:\n"
            "- 1.1 \"retrieval\": Generate one or more query statements for this node.\n"
            "- 1.2 \"answer\": If the answer can be derived from the current node context, directly perform answer reasoning for this question.\n\n"
            "2. When question node Q is in \"processing\" status and has a NON-EMPTY result, there are two options:\n"
            "- 2.1 \"retrieval\": If the result indicates 'need retrieval', generate a retrieval action with specified keywords.\n"
            "- 2.2 \"query\": If the result indicates 'need decomposition', generate a query action to break down the question into sub-questions for further exploration.\n\n"
            "3. When question node Q is in \"terminated\" status:\n"
            "- 3.1 \"query\": The reasoning path is incorrect at this point. Reconsider and generate new questions, inserting them at specific positions.\n\n"
            "4. When question node Q is in \"completed\" status:\n"
            "- 4.1 \"query\": This question has been successfully resolved. Generate queries to address remaining unresolved issues elsewhere.\n\n"
            "5. When the graph provides a complete final answer:\n"
            "- \"stop\": Terminate the reasoning process.\n\n"
            "CRITICAL: Generally speaking, one should first focus on the sub-problems and then on the top-level issues.\n"
        )
        
        P_state = (
            "## Current Full Graph\n"
            + self._build_graph_state_block(graph)  # Default uses json-graph with topological levels
            + "This is a Directed Acyclic Graph (DAG). Each node has a node_id, node_type (\"Question\" or \"Retrieval\"), instruction, result, topo_index (topological order), level (depth), and parent_ids (dependencies). Use this structure to process nodes in order and understand their relationships.\n"
            + "Specifically, for question nodes, there are three statuses (terminated, completed, processing): \"terminated\" indicates that the retrieval system cannot currently answer this question and needs to find a new reasoning point; \"completed\" indicates that this question has been successfully retrieved and answered; \"processing\" indicates that this question has not been decided yet.\n"
            + "Retrieval nodes related to questions with \"terminated\" or \"completed\" status will not be displayed, as they are no longer helpful; retrieval nodes related to \"processing\" questions will be displayed.\n"
            + "Questions with different statuses correspond to different action strategies, as detailed in '## Action Guidelines'.\n"
            + "\n"
        )
        

        return P_plan_role + "\n" + P_action_schema +  "\n" + P_guidelines + "\n" + P_state

    def _initialize_inner_generator(self):
        """初始化专用的 inner generator，用于修复 LLM 输出时出现内容审核错误的情况"""
        # 硬编码的配置
        inner_base_url = "https://maas-api.lanyun.net/v1"
        inner_api_key = "sk-5u42o4eufgspsat2sb7x3cjyf4bfqlg26lsmnf2qfihue33a"
        inner_model = "/maas/deepseek-ai/DeepSeek-V3.2"
        
        # 从 config 获取基础配置
        base_config_dict = dict(self.config.final_config)
        tmp = dict(base_config_dict)
        
        # 设置框架和模型
        tmp["framework"] = "openai"
        tmp["generator_model"] = inner_model
        
        # 设置 openai_setting，使用硬编码的值
        openai_setting = dict(tmp.get("openai_setting", {}))
        openai_setting["api_key"] = inner_api_key
        openai_setting["base_url"] = inner_base_url
        tmp["openai_setting"] = openai_setting
        
        # 初始化 inner generator
        self.inner_generator = get_generator(tmp)

    async def fix_llm_output(self, raw_output: str, error_message: str) -> str:
        """
        使用 inner_generator 修复 LLM 输出。
        
        Args:
            raw_output: 原始的 LLM 输出文本
            error_message: 解析时遇到的错误信息
            
        Returns:
            修复后的文本
        """
        print("规划模块解析输出失败，尝试修复...")
        
        # 构造修复提示
        fix_prompt = (
            "The following LLM output failed to parse. Please fix it to ensure it can be correctly parsed.\n\n"
            f"Error: {error_message}\n\n"
            f"Original output:\n{raw_output}\n\n"
            "IMPORTANT REQUIREMENTS:\n"
            "1. You MUST choose ONLY ONE tag pair that matches the meaning of the original output:\n"
            "   - <query>...</query>\n"
            "   - <retrieval>...</retrieval>\n"
            "   - <answer>...</answer>\n"
            "   - <stop></stop>\n\n"
            "2. The tag pair you choose must preserve the same meaning as the original output.\n\n"
            "3. The valid, parseable JSON string MUST be wrapped inside the chosen tag pair.\n\n"
            "4. Output ONLY the corrected text with the tag pair, without any additional explanation or text outside the tags."
        )
        
        # 调用 inner_generator 进行修复
        from apg_ppl.utils.utils import run_generator_single_async
        fixed_output = await run_generator_single_async(
            self.inner_generator,
            self.prompt_template,
            [{"role": "user", "content": fix_prompt}]
        )
        print(f"修复后的输出: \n\n{fixed_output}\n\n")
        return fixed_output.strip() if fixed_output else raw_output

    # LLM 输出解析
    async def _parse_llm_output(self, raw_output: str, _retry_count: int = 0) -> Dict[str, Any]:
        """
        解析 LLM 输出：根据四种标签判断动作类型，并抽取内部 JSON。

        期望格式（四选一）：
        - <query>...</query>
        - <retrieval>...</retrieval>
        - <answer>...</answer>
        - <stop></stop>
        
        Args:
            raw_output: 原始 LLM 输出
            _retry_count: 内部标志，表示当前重试次数（最多3次）
        """
        try:
            return self._parse_llm_output_internal(raw_output)
        except Exception as exc:  # pylint: disable=broad-except
            # 如果已经重试3次，直接抛出异常
            if _retry_count >= 3:
                print(f"规划模块解析输出失败，已重试{_retry_count}次，抛出异常...")
                raise
            
            # 尝试修复并重试
            error_message = str(exc)
            print(f"规划模块解析输出失败，第{_retry_count + 1}次尝试修复...")
            try:
                fixed_output = await self.fix_llm_output(raw_output, error_message)
                # 使用修复后的输出重新解析（增加重试计数）
                return await self._parse_llm_output(fixed_output, _retry_count=_retry_count + 1)
            except Exception as fix_exc:  # pylint: disable=broad-except
                # 修复过程本身失败，如果已达到最大重试次数，抛出异常
                if _retry_count >= 2:
                    print(f"规划模块修复过程失败，已重试{_retry_count + 1}次，抛出异常...")
                    raise exc from fix_exc
                # 否则继续重试（使用修复失败的错误信息再次尝试修复）
                fix_error_message = str(fix_exc)
                print(f"规划模块修复过程失败，第{_retry_count + 2}次尝试修复...")
                fixed_output = await self.fix_llm_output(raw_output, fix_error_message)
                return await self._parse_llm_output(fixed_output, _retry_count=_retry_count + 1)
    
    def _parse_llm_output_internal(self, raw_output: str) -> Dict[str, Any]:
        """
        内部解析方法：实际执行解析逻辑。
        """
        text = raw_output if isinstance(raw_output, str) else str(raw_output)

        # STOP：只要出现 <stop> 标签就认为是停止
        if re.search(r"<stop\s*>", text, flags=re.IGNORECASE):
            return {"type": "stop", "items": []}

        # QUERY：标签内是一个 JSON 对象，内部有 items 字段
        m_query = re.search(r"<query>([\s\S]*?)</query>", text, flags=re.IGNORECASE)
        if m_query:
            inner = m_query.group(1).strip()
            try:
                obj = json.loads(inner)
                items = obj.get("items", [])
                if not isinstance(items, list):
                    items = []
            except Exception as exc:  # pylint: disable=broad-except
                raise ValueError(f"Failed to parse <query> JSON: {exc}\nRaw: {inner}") from exc
            return {"type": "query", "items": items}

        # RETRIEVAL：标签内是一个 JSON 对象，内部有 items 字段
        # 把text里的retrieival替换为retrieval，避免错误拼写
        text = text.replace("retrieival", "retrieval")
        m_retrieve = re.search(
            r"<retrieval>([\s\S]*?)</retrieval>", text, flags=re.IGNORECASE
        )
        if m_retrieve:
            inner = m_retrieve.group(1).strip()
            try:
                obj = json.loads(inner)
                items = obj.get("items", [])
                if not isinstance(items, list):
                    items = []
            except Exception as exc:  # pylint: disable=broad-except
                raise ValueError(f"Failed to parse <retrieval> JSON: {exc}\nRaw: {inner}") from exc
            return {"type": "retrieval", "items": items}

        # ANSWER：标签内是一个 JSON 对象，内部有 items 字段
        m_answer = re.search(
            r"<answer>([\s\S]*?)</answer>", text, flags=re.IGNORECASE
        )
        if m_answer:
            inner = m_answer.group(1).strip()
            try:
                obj = json.loads(inner)
                items = obj.get("items", [])
                if not isinstance(items, list):
                    items = []
            except Exception as exc:  # pylint: disable=broad-except
                raise ValueError(f"Failed to parse <answer> JSON: {exc}\nRaw: {inner}") from exc
            return {"type": "answer", "items": items}

        # 兜底：无法解析时，直接视为 stop，避免死循环；-1表示无法解析。同时输出下当前的raw_output
        print(f"Failed to parse LLM output: {raw_output}")
        return {"type": "stop", "items": [-1]}


    # 准备规划用的提示词
    def _prepare_prompt_messages(self, graph: Graph) -> List[Dict[str, str]]:
        """
        准备提示词消息（同步和异步共用）。
        """
        if self.generator is None:
            raise RuntimeError("PlanningModule requires a non-None generator.")
        
        prompt_text = self.generate_planing_prompt(graph)
        return [{"role": "user", "content": prompt_text}]

    # ------------------------------------------------------------------ #
    # 对外主接口
    # ------------------------------------------------------------------ #
    
    
    def get_next_action(
        self,
        graph: Graph,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        核心接口：根据当前图，返回一个"下一步动作"字典（同步版本）。

        返回示例：
        {
            "type": "query",
            "items": [
                {"instruction": "...", "parent_node_id": ["q1"]},
                ...
            ]
        }
        或
        {
            "type": "stop",
            "items": []
        }
        
        如果提供了 recorder，会记录本次调用的输入输出到 recorder["planning"]。
        """
        # 记录输入：graph 的 json 格式和 messages
        messages = self._prepare_prompt_messages(graph)
        
        if recorder is not None:
            recorder["planning"] = {
                "input": {
                    "graph": graph.to_json(),
                    "messages": messages,
                },
                "output": None,
            }
        
        raw_output = run_generator_single(self.generator, self.prompt_template, messages)
        # 注意：同步方法中调用异步方法需要使用 asyncio.run 或类似方式
        # 但这里为了兼容，如果修复功能失败，会直接抛出异常（不进行修复）
        import asyncio
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        action = loop.run_until_complete(self._parse_llm_output(raw_output))
        
        # 记录输出：raw_output 和 action
        if recorder is not None:
            recorder["planning"]["output"] = {
                "raw_output": raw_output,
                "action": action,
            }
        
        return action

    async def get_next_action_async(
        self,
        graph: Graph,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        异步版本的核心接口，供 APGPipeline 的异步流程调用。
        
        如果提供了 recorder，会记录本次调用的输入输出到 recorder["planning"]。
        """
        # 记录输入：graph 的 json 格式和 messages
        messages = self._prepare_prompt_messages(graph)
        
        if recorder is not None:
            recorder["planning"] = {
                "input": {
                    "graph": graph.to_json(),
                    "messages": messages,
                },
                "output": None,
            }
        
        raw_output = await run_generator_single_async(
            self.generator, self.prompt_template, messages
        )
        action = await self._parse_llm_output(raw_output)
        
        # 记录输出：raw_output 和 action
        if recorder is not None:
            recorder["planning"]["output"] = {
                "raw_output": raw_output,
                "action": action,
            }
        
        return action


