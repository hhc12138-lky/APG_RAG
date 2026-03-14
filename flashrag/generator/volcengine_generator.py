import os
from typing import List
from copy import deepcopy
import warnings
from tqdm import tqdm
import numpy as np

import asyncio
from openai import AsyncOpenAI
import tiktoken


class VolcengineGenerator:
    """Class for api-based volcengine models using OpenAI-compatible API"""

    def __init__(self, config):
        self.model_name = config["generator_model"]
        self.batch_size = config["generator_batch_size"]
        self.generation_params = config["generation_params"]

        self.volcengine_setting = config.get("volcengine_setting", {})
        
        # 从配置或环境变量获取 API key
        if self.volcengine_setting.get("api_key") is None:
            self.volcengine_setting["api_key"] = os.getenv("VOLCENGINE_API_KEY")
        
        # 从配置或环境变量获取 base_url
        if self.volcengine_setting.get("base_url") is None:
            self.volcengine_setting["base_url"] = os.getenv("VOLCENGINE_BASE_URL")
        
        if self.volcengine_setting.get("base_url") is None:
            raise ValueError("base_url must be provided in volcengine_setting or VOLCENGINE_BASE_URL environment variable")
        
        # 创建 OpenAI 兼容的客户端，指向 volcengine 的 base_url
        client_kwargs = {
            "api_key": self.volcengine_setting.get("api_key"),
            "base_url": self.volcengine_setting.get("base_url"),
        }
        
        # 如果有其他配置项（如 timeout, max_retries 等），也可以添加
        if "timeout" in self.volcengine_setting:
            client_kwargs["timeout"] = self.volcengine_setting["timeout"]
        if "max_retries" in self.volcengine_setting:
            client_kwargs["max_retries"] = self.volcengine_setting["max_retries"]
        
        self.client = AsyncOpenAI(**client_kwargs)

        # # 尝试获取 tokenizer，如果模型名不支持则使用默认编码
        # try:
        #     self.tokenizer = tiktoken.encoding_for_model(self.model_name)
        # except Exception:
        #     # 如果模型名不在 tiktoken 支持列表中，使用 cl100k_base 编码（GPT-3.5/GPT-4 使用）
        #     self.tokenizer = tiktoken.get_encoding("cl100k_base")
        #     warnings.warn(f"Model {self.model_name} not found in tiktoken, using cl100k_base encoding")

    async def get_response(self, input: List, **params):
        '''
        input: List[dict]
        messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": ""}
        ],
        '''
        response = await self.client.chat.completions.create(model=self.model_name, messages=input, **params)
        return response.choices[0]
    
    def get_response_not_async(self, messages: List, **params):
        '''
        input: List[dict]
        messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": ""}
        ],
        '''
        loop = asyncio.get_event_loop()
        response = loop.run_until_complete(self.client.chat.completions.create(model=self.model_name, messages=messages, **params))
        return response.choices[0]

    async def get_batch_response(self, input_list: List[List], batch_size, **params): 
        total_input = [self.get_response(input, **params) for input in input_list]
        all_result = []
        for idx in tqdm(range(0, len(input_list), batch_size), desc="Generation process: "):
            batch_input = total_input[idx : idx + batch_size]
            batch_result = await asyncio.gather(*batch_input)
            all_result.extend(batch_result)

        return all_result

    def generate(self, input_list: List[List], batch_size=None, return_scores=False, **params) -> List[str]:
        # deal with single input
        if len(input_list) == 1:
            input_list = [input_list]
        if batch_size is None:
            batch_size = self.batch_size

        # deal with generation params
        generation_params = deepcopy(self.generation_params)
        generation_params.update(params)
        if "do_sample" in generation_params:
            generation_params.pop("do_sample")

        max_tokens = params.pop("max_tokens", None) or params.pop("max_new_tokens", None)
        if max_tokens is not None:
            generation_params["max_tokens"] = max_tokens
        else:
            generation_params["max_tokens"] = generation_params.get(
                "max_tokens", generation_params.pop("max_new_tokens", None)
            )
        generation_params.pop("max_new_tokens", None)

        if return_scores:
            if generation_params.get("logprobs") is not None:
                generation_params["logprobs"] = True
                warnings.warn("Set logprobs to True to get generation scores.")
            else:
                generation_params["logprobs"] = True

        if generation_params.get("n") is not None:
            generation_params["n"] = 1
            warnings.warn("Set n to 1. It can minimize costs.")
        else:
            generation_params["n"] = 1

        loop = asyncio.get_event_loop()
        result = loop.run_until_complete(self.get_batch_response(input_list, batch_size, **generation_params))

        # parse result into response text and logprob
        scores = []
        response_text = []
        for res in result:
            response_text.append(res.message.content)
            if return_scores:
                if hasattr(res, 'logprobs') and res.logprobs is not None and hasattr(res.logprobs, 'content'):
                    score = np.exp(list(map(lambda x: x.logprob, res.logprobs.content)))
                    scores.append(score)
                else:
                    # 如果没有 logprobs，返回 None 或空列表
                    scores.append(None)
        if return_scores:
            return response_text, scores
        else:
            return response_text

