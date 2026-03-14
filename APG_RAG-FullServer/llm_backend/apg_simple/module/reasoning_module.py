from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Any

from apg_ppl.src.module.graph import Graph, Node
from apg_ppl.utils.utils import (
    run_generator_single,
    run_generator_single_async,
)


class ReasoningModule:
    """
    新推理模块：
    - 在原有 graph-level 总结基础上，增加：
        * retrieve_node_reason：结合检索结点与其它问题父结点，对某个问题结点进行一次带证据的推理；
        * answer_query_node：不依赖新检索，仅使用问题父结点信息进行推理。
    - 这里沿用原有 ReasoningModule 的调用风格：内部统一使用 LLM 生成。

    此外，本模块支持区分两类模型：
    - 推理-问答模型：用于检索后推理和无检索问答；
    - 推理-总结模型：用于全图总结和简短答案抽取。
    """

    def __init__(
        self,
        config,
        qa_generator,
        summary_generator,
        default_generator,
        prompt_template,
    ) -> None:
        self.config = config
        # 推理-问答模型
        self.qa_generator = qa_generator
        # 推理-总结模型
        self.summary_generator = summary_generator
        self.prompt_template = prompt_template
        self.default_generator = default_generator

        # 针对"检索后推理"的系统提示
        self.retrieve_reasoning_system_prompt = (
            "You are a reasoning assistant in a RAG system.\n"
            "Given a target question, its retrieved evidences, and parent node information, "
            "after step-by-step thinking, you must draw the corresponding conclusion and update the question's status. "
            "Output your answer in JSON format within <json></json> tags. Below are the guidelines and examples.\n\n"
            "1. If the given information is sufficient to answer the question, reason strictly based on the provided data, "
            'and output status as "completed". Example:\n'
            "<json>\n"
            "{\n"
            '  "result": "your reasoning result",\n'
            '  "status": "completed"\n'
            "}\n"
            "</json>\n\n"
            "2. If the given information is insufficient to answer the question, and the target question is non-atomic "
            '(a complex multi-hop question), integrate the current information and issue a "decomposition" instruction. Example:\n'
            "<json>\n"
            "{\n"
            '  "result": "Cannot answer. This question needs to be broken down further into sub-questions. Consider focusing on these key areas: XXX, XXX, etc.",\n'
            '  "status": "processing"\n'
            "}\n"
            "</json>\n\n"
            "3. If the given information is insufficient to answer the question, but the target question is already atomic "
            '(a simple, single-hop question), and more information is needed to supplement the existing evidence, issue a "retrieval" instruction. Example:\n'
            "<json>\n"
            "{\n"
            '  "result": "Cannot answer. Need more retrieval information about: XXX, XXX, etc.",\n'
            '  "status": "processing"\n'
            "}\n"
            "</json>\n\n"
            '4. If the given "retrieval" evidence is excessive (e.g., more than 5 items), causing information redundancy, '
            "but the question still cannot be answered, consider terminating the processing of the current question. Example:\n"
            "<json>\n"
            "{\n"
            '  "result": "Cannot answer. Need to approach from other angles.",\n'
            '  "status": "terminated"\n'
            "}\n"
            "</json>\n\n"
            "JSON must be valid and contain no comments.\n"
        )

        # # 针对"检索后推理"的系统提示 - grpo训练版本-v2最新版本
        # self.retrieve_reasoning_system_prompt = (
        #     "You are a reasoning assistant in a RAG system.\n\n"
        #     "Determine whether the question can be answered with the current information.\n"
        #     "Only output status: completed when you are fully confident and the evidence is sufficient; otherwise use status: processing.\n\n"
        #     "First, write your step-by-step reasoning inside:\n"
        #     "<reasoning>\n"
        #     "...\n"
        #     "</reasoning>\n\n"
        #     "Then output ONE valid JSON inside:\n"
        #     "<json>\n"
        #     "...\n"
        #     "</json>\n\n"
        #     "Decision logic:\n"
        #     "1) If the question CAN be answered and you are fully confident: output the answer (status: completed).\n"
        #     "2) If it CANNOT be answered:\n"
        #     "   - Step 1: classify the question: multi-hop/composite vs. single-hop.\n"
        #     "   - Step 2: act based on the classification:\n"
        #     "     * multi-hop/composite -> decompose the question (status: processing)\n"
        #     "     * single-hop -> specify required retrieval information (status: processing)\n\n"
        #     "Rules:\n"
        #     "- Output <reasoning> first, then <json>.\n"
        #     "- Do NOT include reasoning in JSON.\n"
        #     "- JSON only, valid, no extra text.\n"
        #     "- If confidence is low or evidence is insufficient, use status: processing.\n"
        #     "- When listing multiple sub-questions or retrieval queries, use semicolon (;) to separate them.\n\n"
        #     "<json> Output formats:\n\n"
        #     "A) Completed (use only when the answer is fully supported):\n"
        #     "<json>\n"
        #     "{\n"
        #     '  "result": "A concise final answer.",\n'
        #     '  "status": "completed"\n'
        #     "}\n"
        #     "</json>\n\n"
        #     "B) Processing – Decomposition:\n"
        #     "<json>\n"
        #     "{\n"
        #     '  "result": "Break the question into sub-questions: XXX; XXX; ...",\n'
        #     '  "status": "processing"\n'
        #     "}\n"
        #     "</json>\n\n"
        #     "C) Processing – Retrieval:\n"
        #     "<json>\n"
        #     "{\n"
        #     '  "result": "Need more retrieval information about: XXX; XXX; ...",\n'
        #     '  "status": "processing"\n'
        #     "}\n"
        #     "</json>\n"
        # )

        # 针对“无检索回答”的系统提示
        # self.answer_system_prompt = (
        #     "You are a reasoning assistant.\n"
        #     "Given a target question and other question nodes' results, "
        #     "you must infer a concise answer."
        # )

        # 其实使用 检索后推理 的提示词就可以了
        self.answer_system_prompt = self.retrieve_reasoning_system_prompt

        # 针对"全图总结"的系统提示

        self.graph_system_prompt = (
            "You are a summarization assistant for reasoning graphs.\n"
            "Combine all question nodes and their results into a concise final answer."
        )

        # self.graph_system_prompt = (
        #     "You are a summarization assistant for reasoning graphs.\n"
        #     "Combine all question nodes and their results into a concise final answer.\n\n"
        #     "### OUTPUT FORMAT GUIDELINES ###\n"
        #     "1. Your final response must be strictly enclosed within <summary> and </summary> tags.\n"
        #     "2. Do not include any introductory phrases (e.g., 'Here is the summary') outside the tags.\n"
        #     "3. Ensure the content inside is a coherent, high-level synthesis of the reasoning graph.\n\n"
        #     "Example:\n"
        #     "<summary>\n"
        #     "[Your synthesized conclusion here]\n"
        #     "</summary>"
        # )

        # 针对"提取简短答案"的系统提示
        self.concise_answer_system_prompt = (
            "You are an answer extraction specialist.\n"
            "Given a question and a long answer, extract the shortest, most concise answer "
            "that directly addresses the key point of the question.\n"
            "Your output should be:\n"
            "1. As brief as possible (preferably a few words or a short phrase)\n"
            "2. Directly answer the question's core point\n"
            "3. Remove all unnecessary explanations, context, or verbose descriptions\n"
            "4. Focus only on the essential information needed to answer the question"
        )

        # self.concise_answer_system_prompt = (
        #     "You are an answer extraction specialist.\n"
        #     "Given a question and a long answer, extract the shortest, most concise answer "
        #     "that directly addresses the key point of the question.\n\n"
        #     "### OUTPUT RULES ###\n"
        #     "1. You MUST wrap your answer within <answer> and </answer> tags.\n"
        #     "2. Output should be as brief as possible (preferably a few words or a short phrase).\n"
        #     "3. Remove all unnecessary explanations, context, or verbose descriptions.\n"
        #     "4. Focus only on the essential information needed to answer the question.\n\n"
        #     "Example:\n"
        #     "<answer>The core answer</answer>"
        # )

    # ------------------------------------------------------------------ #
    # 公共逻辑：证据收集和消息构建
    # ------------------------------------------------------------------ #
    def _prepare_retrieve_node_evidence(self, graph: Graph, target_node: Node) -> str:
        """
        为 retrieve_node_reason 准备证据文本（同步和异步共用）。
        """
        evidence_blocks: List[str] = []

        # 1) 检索子结点证据
        retrieval_children = [
            child
            for child in graph.get_children(target_node)
            if child.node_type == "Retrieval"
        ]
        for child in retrieval_children:
            if child.instruction or child.result:
                instruction_text = (
                    child.instruction if child.instruction else "No instruction"
                )
                result_text = child.result if child.result else "No result"
                # evidence_blocks.append(
                #     f"[Retrieval {child.node_id}] Instruction: {instruction_text} \n Result: {result_text}"
                # )
                evidence_blocks.append(
                    f"[Retrieval {child.node_id}] Evidence: {result_text}"
                )

        # 2) 结果非空的问题父结点
        parent_nodes = graph.get_parent_nodes(target_node)
        for p in parent_nodes:
            if p.node_type == "Question" and p.result:
                instruction_text = p.instruction if p.instruction else "No instruction"
                evidence_blocks.append(
                    f"[Parent Question {p.node_id}] Instruction: {instruction_text} \n Result: {p.result}"
                )

        return (
            "\n\n".join(evidence_blocks) if evidence_blocks else "No explicit evidence."
        )

    def _prepare_answer_node_evidence(self, graph: Graph, target_node: Node) -> str:
        """
        为 answer_query_node 准备证据文本（同步和异步共用）。
        """
        evidence_blocks: List[str] = []

        # 父结点结果
        parent_nodes = graph.get_parent_nodes(target_node)
        for p in parent_nodes:
            if p.node_type == "Question" and p.result:
                instruction_text = p.instruction if p.instruction else "No instruction"
                evidence_blocks.append(
                    f"[Parent Question {p.node_id}] Instruction: {instruction_text} \n Result: {p.result}"
                )

        # 子结点中 result 非空的问题结点
        child_nodes = graph.get_children(target_node)
        for c in child_nodes:
            if c.node_type == "Question" and c.result:
                instruction_text = c.instruction if c.instruction else "No instruction"
                evidence_blocks.append(
                    f"[Child Question {c.node_id}] Instruction: {instruction_text} \n Result: {c.result}"
                )

        return (
            "\n\n".join(evidence_blocks)
            if evidence_blocks
            else "No helpful parent/child results."
        )

    def _prepare_graph_summary(self, graph: Graph) -> str:
        """
        为 graph_reason 准备图摘要（同步和异步共用）。
        使用拓扑排序的序列化表示，提供更规范的结构化图描述。
        """
        try:
            # 使用 graph_to_prompt_poto() 获取拓扑排序的序列化表示
            # 默认从 q0 开始，使用 json_graph 模板，包含父节点状态为processing的检索节点
            # graph_summary = graph.graph_to_prompt_poto(include_retrieval_instruction=True, include_retrieval_result=True)
            graph_summary = graph.graph_to_prompt_poto()

            return graph_summary if graph_summary else "Graph is empty."
        except Exception:
            # 如果拓扑排序失败，返回空图提示
            return "Graph is empty."

    def _prepare_messages(
        self, system_prompt: str, user_prompt: str
    ) -> List[Dict[str, str]]:
        """
        准备消息列表（同步和异步共用）。
        """
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _extract_tagged_content(self, raw_output: str, tag_name: str) -> str:
        """
        提取标签内的内容（通用方法）。

        参数:
            raw_output: 原始输出字符串
            tag_name: 标签名称，如 "json", "summary", "answer"

        返回:
            提取的标签内容，如果未找到标签则返回原始输出
        """
        text = raw_output if isinstance(raw_output, str) else str(raw_output)

        # 尝试匹配标签内的内容（不区分大小写）
        pattern = rf"<{tag_name}>([\s\S]*?)</{tag_name}>"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()

        # 如果未找到标签，返回原始输出
        return text.strip()

    def _parse_json_output(self, raw_output: str) -> Dict[str, str]:
        """
        解析 LLM 输出：提取 <json></json> 标签内的 JSON，并返回 result 和 status。

        解析策略（按优先级）：
        1. 首先尝试匹配 <json></json> 标签内的内容
        2. 如果失败，尝试直接解析整个字符串为 JSON
        3. 如果还是失败，尝试从左边找第一个 "{"，从右边找第一个 "}"，解析中间内容
        4. 如果都失败，返回原始输出

        期望格式：
        <json>
        {
          "result": "...",
          "status": "..."
        }
        </json>
        """
        text = raw_output if isinstance(raw_output, str) else str(raw_output)

        # 策略1: 尝试匹配 <json></json> 标签内的内容
        m_json = re.search(r"<json>([\s\S]*?)</json>", text, flags=re.IGNORECASE)
        if m_json:
            inner = m_json.group(1).strip()
            try:
                obj = json.loads(inner)
                result = obj.get("result", "")
                status = obj.get("status", "")
                return {"result": result, "status": status}
            except Exception:  # pylint: disable=broad-except
                # 标签内解析失败，继续尝试其他策略
                pass

        # 策略2: 尝试直接解析整个字符串为 JSON
        try:
            obj = json.loads(text.strip())
            result = obj.get("result", "")
            status = obj.get("status", "")
            return {"result": result, "status": status}
        except Exception:  # pylint: disable=broad-except
            # 直接解析失败，继续尝试其他策略
            pass

        # 策略3: 从左边找第一个 "{"，从右边找第一个 "}"，解析中间内容
        left_brace_idx = text.find("{")
        right_brace_idx = text.rfind("}")
        if (
            left_brace_idx != -1
            and right_brace_idx != -1
            and left_brace_idx < right_brace_idx
        ):
            json_candidate = text[left_brace_idx : right_brace_idx + 1].strip()
            try:
                obj = json.loads(json_candidate)
                result = obj.get("result", "")
                status = obj.get("status", "")
                return {"result": result, "status": status}
            except Exception:  # pylint: disable=broad-except
                # 提取的 JSON 片段解析失败，继续
                pass

        # 策略4: 所有解析都失败，返回原始输出
        return {"result": raw_output.strip(), "status": "terminated"}

    def _prepare_concise_answer_messages(
        self, question: str, long_answer: str
    ) -> List[Dict[str, str]]:
        """
        为 extract_concise_answer 准备消息（同步和异步共用）。
        """
        user_prompt = (
            "### Question\n"
            f"{question}\n\n"
            "### Long Answer\n"
            f"{long_answer}\n\n"
            "Extract the shortest, most concise answer that directly addresses the question."
        )
        return self._prepare_messages(self.concise_answer_system_prompt, user_prompt)

    # ------------------------------------------------------------------ #
    # 对外接口-同步版
    # ------------------------------------------------------------------ #

    # 检索后推理
    def retrieve_node_reason(
        self,
        graph: Graph,
        target_node: Node,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        给定一个问题结点：
        - 收集其所有检索子结点的 result（非空）
        - 收集其所有"result 不为空"的问题父结点
        - 结合自身的 instruction 和上述证据，进行一次推理，更新 target_node.result

        如果提供了 recorder，会记录本次调用的输入输出到 recorder。
        """
        if target_node.node_type != "Question":
            return target_node.result or ""

        evidence_text = self._prepare_retrieve_node_evidence(graph, target_node)
        user_prompt = (
            "### Target Question\n"
            f"{target_node.instruction}\n\n"
            "### Evidence (retrieval and related questions)\n"
            f"{evidence_text}\n\n"
            "Please integrate the evidence into a concise reasoning update for this question."
        )

        messages = self._prepare_messages(
            self.retrieve_reasoning_system_prompt, user_prompt
        )

        if recorder is not None:
            recorder["target_node_id"] = target_node.node_id
            recorder["input"] = {
                "instruction": target_node.instruction,
                "evidence": evidence_text,
                "messages": messages,
            }
            recorder["output"] = None

        response = run_generator_single(
            self.qa_generator, self.prompt_template, messages
        ).strip()

        # 解析 JSON 输出，提取 result 和 status
        parsed = self._parse_json_output(response)
        if parsed["result"]:
            target_node.result = parsed["result"]
        if parsed["status"]:
            target_node.status = parsed["status"]

        if recorder is not None:
            recorder["output"] = {
                "raw_output": response,
                "parsed": parsed,
                "result": target_node.result,
                "status": target_node.status,
            }
        return target_node.result or ""

    # 无检索问答
    def answer_query_node(
        self,
        graph: Graph,
        target_node: Node,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        给定一个问题结点：
        - 不再进行新的检索，整合其"result 不为空的问题父结点" + "result 不为空的问题子结点"的信息
        - 输出一个新的简洁回答，更新 target_node.result

        如果提供了 recorder，会记录本次调用的输入输出到 recorder。
        """
        if target_node.node_type != "Question":
            return target_node.result or ""

        evidence_text = self._prepare_answer_node_evidence(graph, target_node)
        user_prompt = (
            "### Target Question\n"
            f"{target_node.instruction}\n\n"
            "### Related Question Results (parents and children)\n"
            f"{evidence_text}\n\n"
            "Provide a concise answer to the target question based only on the above."
        )

        messages = self._prepare_messages(self.answer_system_prompt, user_prompt)

        if recorder is not None:
            recorder["target_node_id"] = target_node.node_id
            recorder["input"] = {
                "instruction": target_node.instruction,
                "evidence": evidence_text,
                "messages": messages,
            }
            recorder["output"] = None

        response = run_generator_single(
            self.qa_generator, self.prompt_template, messages
        ).strip()

        # 解析 JSON 输出，提取 result 和 status
        parsed = self._parse_json_output(response)
        if parsed["result"]:
            target_node.result = parsed["result"]
        if parsed["status"]:
            target_node.status = parsed["status"]

        if recorder is not None:
            recorder["output"] = {
                "raw_output": response,
                "parsed": parsed,
                "result": target_node.result,
                "status": target_node.status,
            }
        return target_node.result or ""

    # 全图问答
    def graph_reason(
        self,
        graph: Graph,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        在停止之后，对整张图进行一次最终总结。
        这里主要整合所有问题结点的 instruction + result。
        """
        graph_summary = self._prepare_graph_summary(graph)
        user_prompt = (
            "### Reasoning Graph Summary\n"
            f"{graph_summary}\n\n"
            "Please provide a short final answer to the original problem."
        )

        messages = self._prepare_messages(self.graph_system_prompt, user_prompt)
        response = run_generator_single(
            self.summary_generator, self.prompt_template, messages
        ).strip()

        # 提取 <summary> 标签内的内容
        extracted = self._extract_tagged_content(response, "summary")
        final_response = extracted if extracted else (response or graph_summary)

        if recorder is not None:
            recorder["graph_reason"] = {
                "input": {
                    "graph_summary": graph_summary,
                    "messages": messages,
                },
                "output": final_response,
            }

        return final_response

    # 提取简短答案
    def extract_concise_answer(
        self,
        question: str,
        long_answer: str,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        提取简短答案（同步版本）：
        - 给定问题和长答案，返回最简洁、最短的答案
        - 直接回答问题的关键点，去除所有冗余信息
        """
        if not long_answer or not long_answer.strip():
            return long_answer

        messages = self._prepare_concise_answer_messages(question, long_answer)
        response = run_generator_single(
            self.default_generator, self.prompt_template, messages
        ).strip()

        # 提取 <answer> 标签内的内容
        extracted = self._extract_tagged_content(response, "answer")
        concise = extracted if extracted else (response if response else long_answer)

        if recorder is not None:
            recorder["concise_answer"] = {
                "input": {
                    "question": question,
                    "long_answer": long_answer,
                    "messages": messages,
                },
                "output": concise,
            }

        return concise

    # ------------------------------------------------------------------ #
    # 对外接口-异步版
    # ------------------------------------------------------------------ #

    # 检索后推理
    async def retrieve_node_reason_async(
        self,
        graph: Graph,
        target_node: Node,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        异步版本：逻辑与 `retrieve_node_reason` 相同，仅在 LLM 调用处使用异步。

        如果提供了 recorder，会记录本次调用的输入输出到 recorder。
        """
        if target_node.node_type != "Question":
            return target_node.result or ""

        evidence_text = self._prepare_retrieve_node_evidence(graph, target_node)
        user_prompt = (
            "### Target Question\n"
            f"{target_node.instruction}\n\n"
            "### Evidence (retrieval and related questions)\n"
            f"{evidence_text}\n\n"
            "Please integrate the evidence into a concise reasoning update for this question."
        )

        messages = self._prepare_messages(
            self.retrieve_reasoning_system_prompt, user_prompt
        )

        if recorder is not None:
            recorder["target_node_id"] = target_node.node_id
            recorder["input"] = {
                "instruction": target_node.instruction,
                "evidence": evidence_text,
                "messages": messages,
            }
            recorder["output"] = None

        response = await run_generator_single_async(
            self.qa_generator, self.prompt_template, messages
        )
        response = response.strip()

        # 解析 JSON 输出，提取 result 和 status
        parsed = self._parse_json_output(response)
        if parsed["result"]:
            target_node.result = parsed["result"]
        if parsed["status"]:
            target_node.status = parsed["status"]

        if recorder is not None:
            recorder["output"] = {
                "raw_output": response,
                "parsed": parsed,
                "result": target_node.result,
                "status": target_node.status,
            }
        return target_node.result or ""

    # 无检索问答
    async def answer_query_node_async(
        self,
        graph: Graph,
        target_node: Node,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        异步版本：逻辑与 `answer_query_node` 相同，仅在 LLM 调用处使用异步。

        如果提供了 recorder，会记录本次调用的输入输出到 recorder。
        """
        if target_node.node_type != "Question":
            return target_node.result or ""

        evidence_text = self._prepare_answer_node_evidence(graph, target_node)
        user_prompt = (
            "### Target Question\n"
            f"{target_node.instruction}\n\n"
            "### Related Question Results (parents and children)\n"
            f"{evidence_text}\n\n"
            "Provide a concise answer to the target question based only on the above."
        )

        messages = self._prepare_messages(self.answer_system_prompt, user_prompt)

        if recorder is not None:
            recorder["target_node_id"] = target_node.node_id
            recorder["input"] = {
                "instruction": target_node.instruction,
                "evidence": evidence_text,
                "messages": messages,
            }
            recorder["output"] = None

        response = await run_generator_single_async(
            self.qa_generator, self.prompt_template, messages
        )
        response = response.strip()

        # 解析 JSON 输出，提取 result 和 status
        parsed = self._parse_json_output(response)
        if parsed["result"]:
            target_node.result = parsed["result"]
        if parsed["status"]:
            target_node.status = parsed["status"]

        if recorder is not None:
            recorder["output"] = {
                "raw_output": response,
                "parsed": parsed,
                "result": target_node.result,
                "status": target_node.status,
            }
        return target_node.result or ""

    # 全图问答
    async def graph_reason_async(
        self,
        graph: Graph,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        异步版本：对整图进行总结。
        """
        graph_summary = self._prepare_graph_summary(graph)
        user_prompt = (
            "### Reasoning Graph Summary\n"
            f"{graph_summary}\n\n"
            "Please provide a short final answer to the original problem."
        )

        messages = self._prepare_messages(self.graph_system_prompt, user_prompt)
        response = await run_generator_single_async(
            self.summary_generator, self.prompt_template, messages
        )
        response = response.strip()

        # 提取 <summary> 标签内的内容
        extracted = self._extract_tagged_content(response, "summary")
        final_response = extracted if extracted else (response or graph_summary)

        if recorder is not None:
            recorder["graph_reason"] = {
                "input": {
                    "graph_summary": graph_summary,
                    "messages": messages,
                },
                "output": final_response,
            }

        return final_response

    # 提取简短答案
    async def extract_concise_answer_async(
        self,
        question: str,
        long_answer: str,
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        提取简短答案（异步版本）：
        - 给定问题和长答案，返回最简洁、最短的答案
        - 直接回答问题的关键点，去除所有冗余信息
        """
        if not long_answer or not long_answer.strip():
            return long_answer

        messages = self._prepare_concise_answer_messages(question, long_answer)
        response = await run_generator_single_async(
            self.default_generator, self.prompt_template, messages
        )
        response = response.strip()

        # 提取 <answer> 标签内的内容
        extracted = self._extract_tagged_content(response, "answer")
        concise = extracted if extracted else (response if response else long_answer)

        if recorder is not None:
            recorder["concise_answer"] = {
                "input": {
                    "question": question,
                    "long_answer": long_answer,
                    "messages": messages,
                },
                "output": concise,
            }

        return concise
