from __future__ import annotations

from typing import Any, List
import asyncio


# ============================================================================
# 格式化辅助函数
# ============================================================================

def _format_for_generator(
    prompt_template: Any,
    messages_or_text: Any,
) -> Any:
    """
    将上层提供的 messages 或纯文本统一转换为底层 generator 所需的格式。

    - 如果提供的是 messages 列表，并且有 prompt_template：调用 prompt_template.get_string(messages=...);
    - 如果提供的是字符串，则按单条 user 消息封装；
    - 如果没有 prompt_template，则直接返回原始 messages/text，由具体 generator 自行处理。
    """
    if prompt_template is None:
        return messages_or_text

    # 已经是 messages 列表
    if isinstance(messages_or_text, list):
        return prompt_template.get_string(messages=messages_or_text)

    # 其他情况，一律视为 user 文本消息
    return prompt_template.get_string(
        messages=[{"role": "user", "content": str(messages_or_text)}]
    )


# ============================================================================
# 同步版本：直接调用 generator.generate
# ============================================================================

def run_generator(
    generator: Any,
    prompt_template: Any,
    messages_or_text: Any,
) -> List[str]:
    """
    统一的 LLM 调用入口（同步版本）：
    - 上层可以传入 messages 列表，也可以传入纯字符串；
    - 内部使用 prompt_template 做格式转换，然后调用 generator.generate。
    """
    if generator is None:
        return []

    formatted = _format_for_generator(prompt_template, messages_or_text)
    outputs = generator.generate([formatted])
    return list(outputs or [])


def run_generator_single(
    generator: Any,
    prompt_template: Any,
    messages_or_text: Any,
) -> str:
    """
    常用场景封装：只关心第一条生成结果，返回 str（同步版本）。
    
    使用场景：planning_module, reasoning_module, refiner_module 的同步方法。
    """
    outputs = run_generator(generator, prompt_template, messages_or_text)
    return outputs[0] if outputs else ""


# ============================================================================
# 异步版本：优先使用 generator.generate_async，否则在线程池中运行同步版本
# ============================================================================

async def run_generator_async(
    generator: Any,
    prompt_template: Any,
    messages_or_text: Any,
) -> List[str]:
    """
    统一的 LLM 调用入口（异步版本）。

    调用链路：
    1. 优先使用 generator.generate_async()（如果存在）
    2. 否则在线程池中运行同步的 generator.generate()

    使用场景：planning_module, reasoning_module, refiner_module 的异步方法。
    """
    if generator is None:
        return []

    # 优先使用异步接口（如 OpenaiGenerator.generate_async）
    if hasattr(generator, "generate_async"):
        formatted = _format_for_generator(prompt_template, messages_or_text)
        outputs = await generator.generate_async([formatted])
        return list(outputs or [])
    
    # 如果没有异步接口，在线程池中运行同步版本
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, run_generator, generator, prompt_template, messages_or_text
    )


async def run_generator_single_async(
    generator: Any,
    prompt_template: Any,
    messages_or_text: Any,
) -> str:
    """
    常用场景封装：只关心第一条生成结果，返回 str（异步版本）。
    
    使用场景：planning_module, reasoning_module, refiner_module 的异步方法。
    """
    outputs = await run_generator_async(generator, prompt_template, messages_or_text)
    return outputs[0] if outputs else ""

