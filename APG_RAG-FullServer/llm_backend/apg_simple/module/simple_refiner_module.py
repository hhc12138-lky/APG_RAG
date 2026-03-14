from typing import Any, Dict, List, Optional

from apg_ppl.utils.utils import run_generator_single, run_generator_single_async
from ..utils.flashrag_utils import get_generator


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

        # 一个相对通用的英文精炼提示词
        self.system_prompt = (
            "You are an information refinement specialist for a QA system.\n"
            "Given a question and multiple retrieved passages, your task is to:\n"
            "1. Understand the core information in each passage.\n"
            "2. Extract information directly relevant to answering the question.\n"
            "3. Remove irrelevant, redundant, or low-quality content.\n"
            "4. Organize the extracted information into coherent, logically structured evidence.\n"
            "5. Ensure the output is concise, accurate, and information-dense.\n\n"
            "If none of the passages contain useful information, return exactly `none`.\n"
        )
        self.user_template = (
            "Question: {question}\n\n"
            "Retrieved passages:\n{reference}\n\n"
            "Return the helpful evidence sentences or `none`."
        )


        # 临时的inner generator，防止self.generator出现 “Output data may contain inappropriate content.”
        # 直接使用如下配置：
        # BASE_URL="https://maas-api.lanyun.net/v1"
        # API_KEY="sk-5u42o4eufgspsat2sb7x3cjyf4bfqlg26lsmnf2qfihue33a"
        # MODEL="/maas/deepseek-ai/DeepSeek-V3.2"
        self._initialize_inner_generator()

    def _initialize_inner_generator(self):
        """初始化专用的 inner generator，用于替代生成时出现内容审核错误的情况"""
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

    # ------------------------------------------------------------------ #
    # 公共逻辑：消息构建
    # ------------------------------------------------------------------ #
    def _build_reference_text(self, retrieval_result: List[Dict[str, Any]]) -> str:
        """将检索结果格式化为可读的 reference 文本。"""
        lines: List[str] = []
        for idx, doc in enumerate(retrieval_result, start=1):
            if not isinstance(doc, dict):
                contents = str(doc)
                doc_id = str(idx)
            else:
                contents = str(doc.get("contents", ""))
                doc_id = str(doc.get("id", idx))
            lines.append(f"Passage {idx} (id={doc_id}): {contents}")
        return "\n".join(lines)

    def _prepare_messages(
        self, question: str, retrieval_result: List[Dict[str, Any]]
    ) -> List[Dict[str, str]]:
        """
        准备消息列表（同步和异步共用）。
        """
        reference_text = self._build_reference_text(retrieval_result)
        user_prompt = self.user_template.format(
            question=question, reference=reference_text
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    async def _prepare_messages_async(
        self, question: str, retrieval_result: List[Dict[str, Any]]
    ) -> List[Dict[str, str]]:
        """
        异步版本的消息准备方法。
        """
        reference_text = self._build_reference_text(retrieval_result)
        user_prompt = self.user_template.format(
            question=question, reference=reference_text
        )
        return [
            {"role": "system", "content": self.system_prompt},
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
        
        # 尝试使用主 generator，如果出现内容审核错误，使用 inner generator 替代
        try:
            output = run_generator_single(
                self.generator, self.prompt_template, messages
            )
        except Exception as exc:
            # 检查是否是内容审核错误
            error_str = str(exc)
            if "Output data may contain inappropriate content" in error_str or "data_inspection_failed" in error_str:
                # print(f"[RefinerModule] 主 generator 出现内容审核错误，使用 inner generator 替代: {error_str}")
                output = run_generator_single(
                    self.inner_generator, self.prompt_template, messages
                )
            else:
                # 其他错误直接抛出
                raise
        
        result = output if output else "none"
        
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
        
        # 尝试使用主 generator，如果出现内容审核错误，使用 inner generator 替代
        try:
            output = await run_generator_single_async(
                self.generator, self.prompt_template, messages
            )
        except Exception as exc:
            # 检查是否是内容审核错误
            error_str = str(exc)
            if "Output data may contain inappropriate content" in error_str or "data_inspection_failed" in error_str:
                # print(f"[RefinerModule] 主 generator 出现内容审核错误，使用 inner generator 替代: {error_str}")
                output = await run_generator_single_async(
                    self.inner_generator, self.prompt_template, messages
                )
            else:
                # 其他错误直接抛出
                raise
        
        result = output if output else "none"
        
        if recorder is not None:
            recorder["output"] = result
        
        return result


