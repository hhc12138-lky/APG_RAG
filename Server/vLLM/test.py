"""
vLLM服务测试脚本
使用OpenaiGenerator进行基本功能测试和高并发性能测试
"""
import sys
import time
import asyncio
import os
from pathlib import Path
from typing import List
import statistics

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from flashrag.generator.openai_generator import OpenaiGenerator

# ============================================
# 测试配置（统一在此处修改）
# ============================================

'''
注意，MODEL_NAME不确定，可以在服务启动后
curl http://localhost:9081/v1/models \
  -H "Authorization: Bearer EMPTY"
或者
curl http://localhost:9081/v1/models \
  -H "Authorization: Bearer sk-254368"

测试得到真实模型名称 比如/root/mount/Models/Qwen/Qwen2.5-0.5B-Instruct

'''

# 服务配置
BASE_URL = "http://localhost:9081/v1"  # vLLM服务的base URL
MODEL_NAME = "/root/mount/Models/Qwen/Qwen2.5-0.5B-Instruct"
API_KEY = "sk-254368"  # API密钥

# OpenaiGenerator配置
GENERATOR_BATCH_SIZE = 4  # 批处理大小
MAX_TOKENS = 512  # 最大生成tokens数
DO_SAMPLE = False  # 是否采样
TEMPERATURE = None  # 温度参数（None表示使用默认值）
TOP_P = None  # Top-p参数（None表示使用默认值）

# 并发测试配置
DEFAULT_CONCURRENT_REQUESTS = 20  # 默认并发测试请求数
DEFAULT_CONCURRENCY = 10  # 默认并发数
CONCURRENT_TEST_MAX_TOKENS = 100  # 并发测试时的最大tokens数

# 批量处理测试配置
DEFAULT_BATCH_SIZE = 5  # 默认批量处理批次大小

# 系统提示词
SYSTEM_PROMPT = "You are a helpful assistant."  # 默认系统提示词
CODING_SYSTEM_PROMPT = "You are a helpful coding assistant."  # 代码生成系统提示词


class VLLMServiceTester:
    """vLLM服务测试类"""
    
    def __init__(self, base_url: str, model_name: str, api_key: str = "EMPTY"):
        """
        初始化测试器
        
        Args:
            base_url: vLLM服务的base URL，例如 "http://localhost:8000/v1"
            model_name: 模型名称
            api_key: API密钥，默认为"EMPTY"
        """
        self.base_url = base_url
        self.model_name = model_name
        self.api_key = api_key
        
        # 创建OpenaiGenerator配置
        self.config = {
            "generator_model": model_name,
            "generator_batch_size": GENERATOR_BATCH_SIZE,
            "generation_params": {
                "do_sample": DO_SAMPLE,
                "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
            },
            "openai_setting": {
                "api_key": api_key,
                "base_url": base_url,
                "api_type": None,
            },
        }
        
        # 初始化生成器
        self.generator = OpenaiGenerator(self.config)
        print(f"✓ 测试器初始化完成")
        print(f"  Base URL: {base_url}")
        print(f"  Model: {model_name}")
    
    def test_basic_functionality(self):
        """基本功能测试"""
        print("\n" + "=" * 60)
        print("基本功能测试")
        print("=" * 60)
        
        test_cases = [
            {
                "name": "简单问答",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "用一句话解释什么是人工智能。"}
                ]
            },
            {
                "name": "多轮对话",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "什么是机器学习？"},
                    {"role": "assistant", "content": "机器学习是人工智能的一个分支。"},
                    {"role": "user", "content": "它和深度学习有什么区别？"}
                ]
            },
            {
                "name": "代码生成",
                "messages": [
                    {"role": "system", "content": CODING_SYSTEM_PROMPT},
                    {"role": "user", "content": "写一个Python函数计算斐波那契数列的第n项。"}
                ]
            },
            {
                "name": "中文理解",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "请解释一下什么是SNN检索，以及它和传统检索方法的区别。"}
                ]
            },
        ]
        
        results = []
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n[{i}/{len(test_cases)}] {test_case['name']}")
            print(f"输入: {test_case['messages'][-1]['content'][:50]}...")
            
            try:
                start_time = time.time()
                responses = self.generator.generate(
                    input_list=[test_case['messages']],
                    show_progress=False,
                )
                elapsed_time = time.time() - start_time
                
                response_text = responses[0] if responses else ""
                print(f"✓ 成功 (耗时: {elapsed_time:.2f}s)")
                print(f"响应: {response_text[:200]}...")
                
                results.append({
                    "name": test_case['name'],
                    "success": True,
                    "time": elapsed_time,
                    "response_length": len(response_text)
                })
            except Exception as e:
                print(f"✗ 失败: {e}")
                results.append({
                    "name": test_case['name'],
                    "success": False,
                    "error": str(e)
                })
        
        # 统计结果
        print("\n" + "-" * 60)
        print("基本功能测试结果统计")
        print("-" * 60)
        success_count = sum(1 for r in results if r.get("success", False))
        print(f"成功: {success_count}/{len(test_cases)}")
        
        if success_count > 0:
            successful_results = [r for r in results if r.get("success", False)]
            avg_time = statistics.mean([r["time"] for r in successful_results])
            print(f"平均响应时间: {avg_time:.2f}s")
            avg_length = statistics.mean([r["response_length"] for r in successful_results])
            print(f"平均响应长度: {avg_length:.0f} 字符")
        
        return results
    
    async def test_concurrent_performance(self, num_requests: int = 20, concurrency: int = 10):
        """
        高并发性能测试
        
        Args:
            num_requests: 总请求数
            concurrency: 并发数
        """
        print("\n" + "=" * 60)
        print("高并发性能测试")
        print("=" * 60)
        print(f"总请求数: {num_requests}")
        print(f"并发数: {concurrency}")
        
        # 准备测试消息
        test_messages = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"请用一句话回答：什么是人工智能？这是第{i}个请求。"}
            ]
            for i in range(num_requests)
        ]
        
        async def single_request(messages, request_id):
            """单个异步请求"""
            try:
                start_time = time.time()
                response = await self.generator.get_response(messages, max_tokens=CONCURRENT_TEST_MAX_TOKENS)
                elapsed_time = time.time() - start_time
                
                response_text = response.message.content if response.message else ""
                return {
                    "request_id": request_id,
                    "success": True,
                    "time": elapsed_time,
                    "response_length": len(response_text)
                }
            except Exception as e:
                return {
                    "request_id": request_id,
                    "success": False,
                    "error": str(e)
                }
        
        # 执行并发测试
        print("\n开始并发测试...")
        start_time = time.time()
        
        # 使用信号量控制并发数
        semaphore = asyncio.Semaphore(concurrency)
        
        async def bounded_request(messages, request_id):
            async with semaphore:
                return await single_request(messages, request_id)
        
        tasks = [
            bounded_request(test_messages[i], i)
            for i in range(num_requests)
        ]
        
        results = await asyncio.gather(*tasks)
        
        total_time = time.time() - start_time
        
        # 统计结果
        print("\n" + "-" * 60)
        print("高并发性能测试结果")
        print("-" * 60)
        
        successful_results = [r for r in results if r.get("success", False)]
        failed_results = [r for r in results if not r.get("success", False)]
        
        print(f"总请求数: {num_requests}")
        print(f"成功: {len(successful_results)}")
        print(f"失败: {len(failed_results)}")
        print(f"总耗时: {total_time:.2f}s")
        
        if successful_results:
            response_times = [r["time"] for r in successful_results]
            print(f"\n响应时间统计:")
            print(f"  平均: {statistics.mean(response_times):.2f}s")
            print(f"  中位数: {statistics.median(response_times):.2f}s")
            print(f"  最小: {min(response_times):.2f}s")
            print(f"  最大: {max(response_times):.2f}s")
            if len(response_times) > 1:
                print(f"  标准差: {statistics.stdev(response_times):.2f}s")
            
            print(f"\n吞吐量:")
            print(f"  QPS (每秒请求数): {len(successful_results) / total_time:.2f}")
            print(f"  TPS (每秒tokens，估算): {sum(r['response_length'] for r in successful_results) / total_time:.2f}")
        
        if failed_results:
            print(f"\n失败请求详情:")
            for r in failed_results[:5]:  # 只显示前5个失败请求
                print(f"  请求 {r['request_id']}: {r.get('error', 'Unknown error')}")
        
        return results
    
    def test_batch_processing(self, batch_size: int = 5):
        """批量处理测试"""
        print("\n" + "=" * 60)
        print("批量处理测试")
        print("=" * 60)
        print(f"批次大小: {batch_size}")
        
        test_messages_list = [
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"请用一句话解释什么是{i}。"}
            ]
            for i in ["机器学习", "深度学习", "自然语言处理", "计算机视觉", "强化学习"]
        ]
        
        try:
            start_time = time.time()
            responses = self.generator.generate(
                input_list=test_messages_list,
                batch_size=batch_size,
                show_progress=True,
            )
            elapsed_time = time.time() - start_time
            
            print(f"\n✓ 批量处理成功 (耗时: {elapsed_time:.2f}s)")
            print(f"处理了 {len(responses)} 个请求")
            print(f"平均每个请求: {elapsed_time / len(responses):.2f}s")
            
            print("\n响应示例:")
            for i, response in enumerate(responses[:3], 1):
                print(f"  [{i}] {response[:100]}...")
            
            return True
        except Exception as e:
            print(f"✗ 批量处理失败: {e}")
            return False


def main():
    """主测试函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="vLLM服务测试脚本")
    parser.add_argument(
        "--base-url",
        type=str,
        default=BASE_URL,
        help="vLLM服务的base URL"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="模型名称（如果不指定，将从环境变量或配置获取）"
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=API_KEY,
        help="API密钥"
    )
    parser.add_argument(
        "--test",
        type=str,
        choices=["basic", "concurrent", "batch", "all"],
        default="all",
        help="测试类型: basic(基本功能), concurrent(并发性能), batch(批量处理), all(全部)"
    )
    parser.add_argument(
        "--concurrent-requests",
        type=int,
        default=DEFAULT_CONCURRENT_REQUESTS,
        help="并发测试的请求数"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help="并发测试的并发数"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="批量处理测试的批次大小"
    )
    
    args = parser.parse_args()
    
    # 确定模型名称
    model_name = args.model if args.model is not None else MODEL_NAME
    
    # 创建测试器
    tester = VLLMServiceTester(
        base_url=args.base_url,
        model_name=model_name,
        api_key=args.api_key
    )
    
    # 运行测试
    if args.test in ["basic", "all"]:
        tester.test_basic_functionality()
    
    if args.test in ["concurrent", "all"]:
        asyncio.run(tester.test_concurrent_performance(
            num_requests=args.concurrent_requests,
            concurrency=args.concurrency
        ))
    
    if args.test in ["batch", "all"]:
        tester.test_batch_processing(batch_size=args.batch_size)
    
    print("\n" + "=" * 60)
    print("所有测试完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()

