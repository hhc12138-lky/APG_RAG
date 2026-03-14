import re
from typing import Any, Dict, List, Optional

from apg_ppl.utils.utils import run_generator_single, run_generator_single_async


class RefinerModule:
    """
    使用 LLM 对检索结果进行精炼的模块（新架构复用逻辑）。

    给定一个问题和对应的检索结果列表（retrieval_result），返回总结/精炼后的文本（或 'none'）。
    检索结果格式示例：
        "retrieval_result": [
            {"id": "xxx", "contents": "..."},
            ...
        ]
    """
    
    # TODO：1. 先测试refiner model的效果。2. 然后写一个ICL Prompt

    def __init__(self, config, generator, prompt_template):
        """
        Args:
            config: 全局配置
            generator: 已经构建好的生成器实例（如 OpenaiGenerator）
            prompt_template: 提示词模板实例（如 OpenAI_API_PromptTemplate）
        """
        self.config = config
        self.generator = generator
        self.prompt_template = prompt_template

        # 给未训练的模型使用
        self.ICL_system_prompt = """You are a denoising and information distillation model.

Given a query and multiple retrieved documents (Title + Content), identify noise and distill the useful info.

Rules:
- Analyze each document in order.
- Identify Relevant (helps the query), Irrelevant (unrelated), and Distracting (appears related but not helpful).
- Explain why Distracting content is misleading.
- If nothing useful, set Relevant: none.
- Output distilled useful info in <answer>; even if the document is misleading or irrelevant, you must still provide some relevant content related to the query.
- Do NOT invent facts unless supported.
- Always wrap your output with <think></think> and <answer></answer>.

For <answer>, handle the following scenarios:
1. **If useful information can lead to the final answer:**
   - Summarize the relevant content.
   - Provide the **final answer** based on the relevant content.
   
2. **If useful information is insufficient to derive an answer:**
   - Summarize the relevant content, even if it is insufficient, and ensure some relevant information is provided (even if the document is distracting or misleading).
   
3. **If no relevant information is found (only distracting or irrelevant content):**
   - **DO NOT output "none"**. Provide any relevant content or explanation that could help with the query, even if the document is misleading or irrelevant.

Output format (STRICT):
<think>
Doc 1 (Example Title)
- Relevant: [1-2 sentence summary of relevant content]
- Irrelevant: [1-2 sentence summary of irrelevant content]
- Distracting: [1 sentence explanation of why it is misleading]
- Decision: Useful / Not useful

... (continue for all docs)
</think>
<answer>
useful information from documents, even if misleading, or summary of relevant content
</answer>
"""


        # 给经过训练的模型使用；训练/推理使用的提示词（与 训练格式 保持一致）
        self.system_prompt = """You are a denoising model for analyzing retrieved documents.

Rules:
- Classify each document as Relevant, Irrelevant, or Distracting.
- Explain why content is Distracting.
- If useful, summarize the relevant content and provide the final answer.
- Even if the document is misleading or irrelevant, extract and summarize any relevant content.
- Ensure that the relevant content from all documents is merged into a coherent and consistent response.

Output format:
<think>
Doc 1 (Title)
- Relevant: [summary of relevant content]
- Irrelevant: [summary of irrelevant content]
- Distracting: [explanation of why it is misleading]
- Decision: Useful / Not useful
</think>
<answer>
Merged, coherent summary of relevant content from all documents.
</answer>
"""

        # 用户提示词模板（与 训练格式 保持一致）
        self.user_template = """Query:
{query}

Documents:
{documents}
"""

    # ------------------------------------------------------------------ #
    # 公共逻辑：消息构建和解析
    # ------------------------------------------------------------------ #
    def _parse_answer(self, text: str) -> str:
        """
        从输出文本中解析 <answer></answer> 标签中的内容。
        
        匹配策略（按优先级）：
        1. 首先匹配 <answer></answer> 标签中的内容
        2. 如果失败，提取 <answer> 后面的内容（即使没有闭合标签）
        3. 如果还不行，使用原内容
        4. 如果原内容为空，才返回 "none"
        
        Args:
            text: LLM 的原始输出文本
            
        Returns:
            解析出的答案内容，如果未找到则返回 "none"
        """
        if not text:
            return "none"
        
        # 策略1: 尝试匹配完整的 <answer></answer> 标签
        m_answer = re.search(
            r"<answer>([\s\S]*?)</answer>", text, flags=re.IGNORECASE
        )
        if m_answer:
            result = m_answer.group(1).strip()
            if result:
                return result
        
        # 策略2: 尝试提取 <answer> 后面的内容（即使没有闭合标签）
        m_answer_open = re.search(
            r"<answer>([\s\S]*)", text, flags=re.IGNORECASE
        )
        if m_answer_open:
            result = m_answer_open.group(1).strip()
            if result:
                return result
        
        # 策略3: 使用原内容
        text_stripped = text.strip()
        if text_stripped:
            return text_stripped
        
        # 策略4: 原内容为空，返回 "none"
        return "none"
    
    
    def _build_reference_text(self, retrieval_result: List[Dict[str, Any]]) -> str:
        """将检索结果格式化为可读的 reference 文本（与 训练格式 保持一致）。"""
        lines: List[str] = []
        for idx, doc in enumerate(retrieval_result, start=1):
            if not isinstance(doc, dict):
                contents = str(doc)
                doc_id = str(idx)
                title = f"Passage {idx}"
            else:
                contents = str(doc.get("contents") or doc.get("content") or "")
                doc_id = str(doc.get("id", idx))
                title = str(doc.get("title", f"Passage {idx}"))
            lines.append(f"[Doc {idx}]\nTitle: {title}\nContent: {contents}")
        return "\n\n".join(lines) if lines else "none"

    def _get_system_prompt(self) -> str:
        """
        根据配置判断是否使用专用独立模型，返回相应的 system_prompt。
        - 如果使用专用模型（USE_REFINER_MODEL=True），返回 self.system_prompt（训练后的模型用）
        - 否则返回 self.ICL_system_prompt（未训练的模型用ICL prompt）
        """
        base_config_dict = dict(self.config.final_config)
        env_cfg = base_config_dict.get("env_config", {}) or {}
        use_refiner_model = env_cfg.get("USE_REFINER_MODEL", False)
        
        if use_refiner_model:
            return self.system_prompt
        else:
            return self.ICL_system_prompt

    def _prepare_messages(
        self, question: str, retrieval_result: List[Dict[str, Any]]
    ) -> List[Dict[str, str]]:
        """
        准备消息列表（同步和异步共用，与 训练格式 保持一致）。
        """
        documents_text = self._build_reference_text(retrieval_result)
        user_prompt = self.user_template.format(
            query=question, documents=documents_text
        )
        return [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": user_prompt},
        ]

    async def _prepare_messages_async(
        self, question: str, retrieval_result: List[Dict[str, Any]]
    ) -> List[Dict[str, str]]:
        """
        异步版本的消息准备方法（与 训练格式 保持一致）。
        """
        documents_text = self._build_reference_text(retrieval_result)
        user_prompt = self.user_template.format(
            query=question, documents=documents_text
        )
        return [
            {"role": "system", "content": self._get_system_prompt()},
            {"role": "user", "content": user_prompt},
        ]

    # ------------------------------------------------------------------ #
    # 对外接口
    # ------------------------------------------------------------------ #
    def refine(
        self,
        question: str,
        retrieval_result: List[Dict[str, Any]],
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        使用 LLM 对检索结果进行精炼（同步版本）。

        Args:
            question: 原始问题
            retrieval_result: 检索结果列表（每个元素为 dict，至少包含 'contents' 键）
            recorder: 可选的记录字典，用于记录输入输出

        Returns:
            精炼后的文本字符串，如果模型认为没有有用信息，应返回 'none'。
        """
        if not retrieval_result:
            return "none"

        messages = self._prepare_messages(question, retrieval_result)
        
        if recorder is not None:
            recorder["input"] = {
                "question": question,
                "retrieval_result": retrieval_result,
                "messages": messages,
            }

        output = run_generator_single(
            self.generator, self.prompt_template, messages
        )
        result = self._parse_answer(output) if output else "none"
        
        if recorder is not None:
            recorder["output"] = result
        
        return result

    async def refine_async(
        self,
        question: str,
        retrieval_result: List[Dict[str, Any]],
        recorder: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        异步版本的精炼接口，便于在 async pipeline 中并发调用。
        使用异步版本的 _prepare_messages_async 以避免阻塞事件循环。
        
        Args:
            question: 原始问题
            retrieval_result: 检索结果列表（每个元素为 dict，至少包含 'contents' 键）
            recorder: 可选的记录字典，用于记录输入输出
        """
        if not retrieval_result:
            return "none"

        messages = await self._prepare_messages_async(question, retrieval_result)
        
        if recorder is not None:
            recorder["input"] = {
                "question": question,
                "retrieval_result": retrieval_result,
                "messages": messages,
            }
        
        output = await run_generator_single_async(
            self.generator, self.prompt_template, messages
        )
        result = self._parse_answer(output) if output else "none"
        
        if recorder is not None:
            recorder["output"] = result
        
        return result


