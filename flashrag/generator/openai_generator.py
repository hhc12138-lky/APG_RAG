import os
from typing import List
from copy import deepcopy
import warnings
from tqdm import tqdm
import numpy as np

import asyncio
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI, AsyncAzureOpenAI
import tiktoken


class OpenaiGenerator:
    """基于API的OpenAI模型生成器类"""

    def __init__(self, config, need_tokenizer=False):
        """
        初始化OpenAI生成器
        
        Args:
            config: 配置字典，包含以下键：
                - generator_model: 模型名称
                - generator_batch_size: 批处理大小
                - generation_params: 生成参数
                - openai_setting: OpenAI设置字典，包含：
                    - api_key: API密钥
                    - base_url: API基础URL（可选）
                    - api_type: API类型（"azure"或其他，可选）
            need_tokenizer: 是否需要tokenizer，默认为False
        """
        # 从配置中获取模型名称、批处理大小和生成参数
        self.model_name = config["generator_model"]
        self.batch_size = config["generator_batch_size"]
        self.generation_params = config["generation_params"]

        # 获取OpenAI设置
        self.openai_setting = config["openai_setting"]
        
        # 显式地从openai_setting中获取API key
        api_key = self.openai_setting.get("api_key")
        if api_key is None:
            # 如果配置中没有API key，尝试从环境变量获取
            api_key = os.getenv("OPENAI_API_KEY")
        
        # 显式地从openai_setting中获取base_url（可选）
        base_url = self.openai_setting.get("base_url")
        
        # 检查是否为Azure API类型
        api_type = self.openai_setting.get("api_type")
        
        # 根据API类型实例化不同的客户端
        if api_type == "azure":
            # 使用Azure OpenAI客户端
            # 构建Azure OpenAI的参数字典，排除api_type
            azure_params = {"api_key": api_key}
            if base_url:
                azure_params["azure_endpoint"] = base_url
            # 添加其他可能的Azure参数（如api_version等）
            for key, value in self.openai_setting.items():
                if key not in ["api_type", "api_key", "base_url"]:
                    azure_params[key] = value
            self.client = AsyncAzureOpenAI(**azure_params)
        else:
            # 使用标准OpenAI客户端
            # 显式地传递参数给AsyncOpenAI
            openai_params = {"api_key": api_key}
            if base_url:
                openai_params["base_url"] = base_url
            # 添加其他可能的参数（排除api_type）
            for key, value in self.openai_setting.items():
                if key not in ["api_type", "api_key", "base_url"]:
                    openai_params[key] = value
            self.client = AsyncOpenAI(**openai_params)

        # 如果需要tokenizer，则初始化tiktoken tokenizer
        if need_tokenizer:
            self.tokenizer = tiktoken.encoding_for_model(self.model_name)
        else:
            self.tokenizer = None

    async def get_response(self, input: List, **params):
        """
        异步获取单个输入的响应
        
        Args:
            input: 消息列表，格式为：
                [
                    {"role": "system", "content": "系统提示"},
                    {"role": "user", "content": "用户消息"}
                ]
            **params: 其他生成参数（如temperature、max_tokens等）
        
        Returns:
            response.choices[0]: 第一个选择结果
        """
        response = await self.client.chat.completions.create(model=self.model_name, messages=input, **params)
        return response.choices[0]
    
    def get_response_not_async(self, messages: List, **params):
        """
        同步获取单个输入的响应（非异步版本）
        
        Args:
            messages: 消息列表，格式为：
                [
                    {"role": "system", "content": "系统提示"},
                    {"role": "user", "content": "用户消息"}
                ]
            **params: 其他生成参数（如temperature、max_tokens等）
        
        Returns:
            response.choices[0]: 第一个选择结果
        """
        loop = asyncio.get_event_loop()
        response = loop.run_until_complete(self.client.chat.completions.create(model=self.model_name, messages=messages, **params))
        return response.choices[0]


    async def get_batch_response(
        self,
        input_list: List[List],
        batch_size,
        show_progress: bool = False,
        **params,
    ):
        """
        异步批量获取多个输入的响应
        
        Args:
            input_list: 输入消息列表的列表，每个元素是一个消息列表
            batch_size: 批处理大小，每次处理的输入数量
            **params: 其他生成参数
        
        Returns:
            all_result: 所有输入对应的响应结果列表
        """
        # 为每个输入创建异步任务
        total_input = [self.get_response(input, **params) for input in input_list]
        all_result = []

        indices = range(0, len(input_list), batch_size)
        iterator = (
            tqdm(indices, desc="Generation process: ")
            if show_progress
            else indices
        )

        for idx in iterator:
            batch_input = total_input[idx : idx + batch_size]
            # 并发执行当前批次的所有请求
            batch_result = await asyncio.gather(*batch_input)
            all_result.extend(batch_result)

        return all_result

    def generate(self, input_list: List[List], batch_size=None, return_scores=False, **params) -> List[str]:
        """
        生成文本的主要方法
        
        Args:
            input_list: 输入消息列表的列表，每个元素是一个消息列表，
                        也允许直接传入单个消息列表（自动包装为列表）
            batch_size: 批处理大小，如果为None则使用配置中的默认值
            return_scores: 是否返回生成分数（logprobs），默认为False
            **params: 其他生成参数，会覆盖配置中的默认参数
        
        Returns:
            如果return_scores为False: 返回生成的文本列表
            如果return_scores为True: 返回(文本列表, 分数列表)的元组
        """
        # 兼容两种输入形式：
        # 1) [messages, messages, ...]
        # 2) messages（单个消息列表）
        if input_list and isinstance(input_list[0], dict):
            # 传进来的是单个消息列表：messages = [{"role": ..., "content": ...}, ...]
            input_list = [input_list]
        # 如果没有指定batch_size，使用配置中的默认值
        if batch_size is None:
            batch_size = self.batch_size

        # 处理生成参数：合并默认参数和传入的参数
        generation_params = deepcopy(self.generation_params)
        generation_params.update(params)
        # OpenAI API不支持do_sample参数，移除它
        if "do_sample" in generation_params:
            generation_params.pop("do_sample")

        # 处理max_tokens参数：支持max_tokens和max_new_tokens两种命名
        max_tokens = params.pop("max_tokens", None) or params.pop("max_new_tokens", None)
        if max_tokens is not None:
            generation_params["max_tokens"] = max_tokens
        else:
            generation_params["max_tokens"] = generation_params.get(
                "max_tokens", generation_params.pop("max_new_tokens", None)
            )
        # 确保移除max_new_tokens，只使用max_tokens
        generation_params.pop("max_new_tokens", None)

        # 如果需要返回分数，设置logprobs为True
        if return_scores:
            if generation_params.get("logprobs") is not None:
                generation_params["logprobs"] = True
                warnings.warn("Set logprobs to True to get generation scores.")
            else:
                generation_params["logprobs"] = True

        # 为了最小化成本，将n设置为1（只生成一个响应）
        if generation_params.get("n") is not None:
            generation_params["n"] = 1
            warnings.warn("Set n to 1. It can minimize costs.")
        else:
            generation_params["n"] = 1

        # 运行异步批量生成
        # 注意：generate 可能在不同线程中被调用（例如使用 ThreadPoolExecutor 并行推理），
        # 此时当前线程默认是没有 event loop 的，需要显式创建并绑定。
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            # 在线程中调用时会触发 "There is no current event loop in thread ..."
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

        # 解析结果：提取响应文本和分数（如果请求）
        scores = []
        response_text = []
        for res in result:
            response_text.append(res.message.content)
            if return_scores:
                # 计算每个token的概率分数（exp(logprob)）
                score = np.exp(list(map(lambda x: x.logprob, res.logprobs.content)))
                scores.append(score)
        if return_scores:
            return response_text, scores
        else:
            return response_text

    async def generate_async(self, input_list: List[List], batch_size=None, return_scores=False, **params):
        """
        异步版本的生成文本方法
        
        Args:
            input_list: 输入消息列表的列表，每个元素是一个消息列表，
                        也允许直接传入单个消息列表（自动包装为列表）
            batch_size: 批处理大小，如果为None则使用配置中的默认值
            return_scores: 是否返回生成分数（logprobs），默认为False
            **params: 其他生成参数，会覆盖配置中的默认参数
        
        Returns:
            如果return_scores为False: 返回生成的文本列表
            如果return_scores为True: 返回(文本列表, 分数列表)的元组
        """
        # 兼容两种输入形式：
        # 1) [messages, messages, ...]
        # 2) messages（单个消息列表）
        if input_list and isinstance(input_list[0], dict):
            # 传进来的是单个消息列表：messages = [{"role": ..., "content": ...}, ...]
            input_list = [input_list]
        # 如果没有指定batch_size，使用配置中的默认值
        if batch_size is None:
            batch_size = self.batch_size

        # 处理生成参数：合并默认参数和传入的参数
        # 注意：不要修改传入的 params 字典，使用副本以避免在异步环境中造成竞态条件
        params_copy = deepcopy(params)
        generation_params = deepcopy(self.generation_params)
        generation_params.update(params_copy)
        # OpenAI API不支持do_sample参数，移除它
        if "do_sample" in generation_params:
            generation_params.pop("do_sample")

        # 处理max_tokens参数：支持max_tokens和max_new_tokens两种命名
        # 从 params_copy 中获取，而不是直接修改 params
        max_tokens = params_copy.pop("max_tokens", None) or params_copy.pop("max_new_tokens", None)
        if max_tokens is not None:
            generation_params["max_tokens"] = max_tokens
        else:
            generation_params["max_tokens"] = generation_params.get(
                "max_tokens", generation_params.pop("max_new_tokens", None)
            )
        # 确保移除max_new_tokens，只使用max_tokens
        generation_params.pop("max_new_tokens", None)

        # 如果需要返回分数，设置logprobs为True
        if return_scores:
            if generation_params.get("logprobs") is not None:
                generation_params["logprobs"] = True
                warnings.warn("Set logprobs to True to get generation scores.")
            else:
                generation_params["logprobs"] = True

        # 为了最小化成本，将n设置为1（只生成一个响应）
        if generation_params.get("n") is not None:
            generation_params["n"] = 1
            warnings.warn("Set n to 1. It can minimize costs.")
        else:
            generation_params["n"] = 1

        # 直接使用异步批量生成
        result = await self.get_batch_response(
            input_list,
            batch_size,
            show_progress=generation_params.pop("show_progress", False),
            **generation_params,
        )

        # 解析结果：提取响应文本和分数（如果请求）
        scores = []
        response_text = []
        for res in result:
            response_text.append(res.message.content)
            if return_scores:
                # 计算每个token的概率分数（exp(logprob)）
                score = np.exp(list(map(lambda x: x.logprob, res.logprobs.content)))
                scores.append(score)
        if return_scores:
            return response_text, scores
        else:
            return response_text


if __name__ == "__main__":
    """
    简单示例：演示如何构造最小配置并启动 OpenaiGenerator。
    
    参考 apg_ppl/exp.py：
      - 从 apg_ppl/.env 中读取 MODEL / API_KEY / BASE_URL
      - 构造只包含生成相关字段的 config 字典
      - 调用 OpenaiGenerator.generate 生成一条回复
    """
    # 1. 加载环境变量（与 apg_ppl/exp.py 中保持一致的 .env 路径）
    ROOT = Path("/root/mount/ReasoningRAG/APG_RAG/apg_ppl")
    ENV_CONFIG_PATH = ROOT / ".env"
    if ENV_CONFIG_PATH.exists():
        load_dotenv(ENV_CONFIG_PATH)

    # 从环境变量中读取必要信息
    # 如果 .env 中没有设置，可以直接依赖系统环境变量
    model_name = os.getenv("MODEL", "gpt-4.1-mini")  # 默认给一个占位模型名
    api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("BASE_URL")  # 例如: https://api.openai.com/v1 或自建网关

    # 2. 构造最小配置字典（只保留 OpenaiGenerator 真正需要的字段）
    example_config = {
        # 生成器基础配置
        "generator_model": model_name,
        "generator_batch_size": 4,
        "generation_params": {  # 生成参数
            "do_sample": False,
            "max_tokens": 1024,
            "temperature": None,
            "top_p": None,
        },
        # OpenAI / Azure OpenAI 相关设置
        "openai_setting": {
            "api_key": api_key,     # 若为 None，OpenaiGenerator 内部会再尝试从 OPENAI_API_KEY 读取
            "base_url": base_url,   # 若为 None，则使用默认官方地址
            "api_type": None,       # 如需走 Azure，可设置为 "azure" 并补充其他参数
            # 例如 Azure 时可额外提供:
            # "api_version": "2024-02-15-preview",
            # "azure_deployment": "your-deployment-name",
        },
    }

    # 3. 初始化生成器
    generator = OpenaiGenerator(example_config)

    # 4. 构造一个简单的对话消息并生成回复
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "用一两句话解释一下什么是 SNN 检索。"},
    ]

    try:
        responses = generator.generate(
            input_list=[messages],
            show_progress=False,
        )
        print("Model response:")
        for i, text in enumerate(responses):
            print(f"[{i}] {text}")
    except Exception as e:
        print(f"Error when calling OpenaiGenerator: {e}")