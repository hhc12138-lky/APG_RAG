"""
句子重排序服务测试脚本

用于测试服务的各项功能，包括健康检查、单个请求、批量请求等。
"""

import sys
sys.path.append("/root/mount/ReasoningRAG/APG_RAG")

import asyncio
import json
from sentence_rerank_server.client import SentenceRerankClient


# 测试数据
TEST_QUESTION = "What is machine learning and how does it work?"

TEST_RETRIEVAL_RESULTS = [
    {
        "id": "4324756",
        "contents": "\"Machine Learning\"\nMachine learning is a subset of artificial intelligence that focuses on the development of algorithms and statistical models that enable computer systems to perform tasks without explicit instructions. The system learns from data patterns and makes decisions or predictions based on that learning. There are three main types of machine learning: supervised learning, unsupervised learning, and reinforcement learning."
    },
    {
        "id": "4324758",
        "contents": "\"Deep Learning\"\nDeep learning is a subset of machine learning that uses neural networks with multiple layers (hence 'deep') to analyze various factors of data. It mimics the way the human brain processes information and learns from experience. Deep learning has been particularly successful in areas such as image recognition, natural language processing, and speech recognition."
    },
    {
        "id": "4324759",
        "contents": "\"Neural Networks\"\nNeural networks are computing systems inspired by biological neural networks. They consist of interconnected nodes (neurons) organized in layers. Each connection has a weight that is adjusted during training. The network processes input data through these layers, with each layer transforming the data in some way, until it produces an output."
    },
    {
        "id": "4324760",
        "contents": "\"Supervised Learning\"\nSupervised learning is a type of machine learning where the algorithm learns from labeled training data. The model makes predictions or decisions based on input-output pairs provided during training. Common supervised learning tasks include classification (predicting categories) and regression (predicting numerical values)."
    },
]

TEST_CONFIG = {
    "sentence_reserve_ratio": 0.5,
    "sentence_rank_alpha": 0.8,
    "sentence_rank_max_context_words": 100,
}


async def test_health_check(client: SentenceRerankClient):
    """测试健康检查"""
    print("\n" + "="*60)
    print("测试 1: 健康检查")
    print("="*60)
    
    health = await client.health_check()
    print(f"健康状态: {json.dumps(health, indent=2, ensure_ascii=False)}")
    
    assert health.get("status") == "healthy", "服务不健康"
    print("✅ 健康检查通过")


async def test_single_filter(client: SentenceRerankClient):
    """测试单个过滤请求"""
    print("\n" + "="*60)
    print("测试 2: 单个过滤请求")
    print("="*60)
    
    print(f"问题: {TEST_QUESTION}")
    print(f"检索结果数量: {len(TEST_RETRIEVAL_RESULTS)}")
    
    filtered_results = await client.filter_retrieval_results(
        question=TEST_QUESTION,
        retrieval_results=TEST_RETRIEVAL_RESULTS,
        config=TEST_CONFIG,
    )
    
    print(f"\n过滤后结果数量: {len(filtered_results)}")
    print("\n前 3 个结果:")
    for i, result in enumerate(filtered_results[:3], 1):
        print(f"\n  [{i}]")
        print(f"    ID: {result.get('id', 'N/A')}")
        contents = result.get('contents', '')
        print(f"    Contents (前200字符): {contents[:200]}...")
        print(f"    Score: {result.get('sentence_avg_score', 'N/A')}")
    
    assert len(filtered_results) > 0, "过滤结果为空"
    assert all("contents" in r for r in filtered_results), "结果缺少 contents 字段"
    print("\n✅ 单个过滤请求测试通过")


async def test_batch_filter(client: SentenceRerankClient):
    """测试批量过滤请求"""
    print("\n" + "="*60)
    print("测试 3: 批量过滤请求")
    print("="*60)
    
    batch_requests = [
        {
            "question": "What is machine learning?",
            "retrieval_results": TEST_RETRIEVAL_RESULTS[:2],
            "config": TEST_CONFIG,
        },
        {
            "question": "How does deep learning work?",
            "retrieval_results": TEST_RETRIEVAL_RESULTS[1:3],
            "config": TEST_CONFIG,
        },
        {
            "question": "What are neural networks?",
            "retrieval_results": TEST_RETRIEVAL_RESULTS[2:],
            "config": TEST_CONFIG,
        },
    ]
    
    print(f"批量请求数量: {len(batch_requests)}")
    
    results = await client.batch_filter_retrieval_results(batch_requests)
    
    print(f"\n返回结果数量: {len(results)}")
    for i, result in enumerate(results, 1):
        print(f"  请求 {i}: {len(result)} 个过滤结果")
    
    assert len(results) == len(batch_requests), "批量结果数量不匹配"
    assert all(isinstance(r, list) for r in results), "结果格式不正确"
    print("\n✅ 批量过滤请求测试通过")


async def test_concurrent_requests(client: SentenceRerankClient):
    """测试并发请求"""
    print("\n" + "="*60)
    print("测试 4: 并发请求")
    print("="*60)
    
    num_requests = 10
    print(f"并发请求数量: {num_requests}")
    
    tasks = [
        client.filter_retrieval_results(
            question=TEST_QUESTION,
            retrieval_results=TEST_RETRIEVAL_RESULTS,
            config=TEST_CONFIG,
        )
        for _ in range(num_requests)
    ]
    
    import time
    start_time = time.time()
    results = await asyncio.gather(*tasks)
    end_time = time.time()
    
    elapsed_time = end_time - start_time
    print(f"\n总耗时: {elapsed_time:.2f} 秒")
    print(f"平均每个请求: {elapsed_time/num_requests:.2f} 秒")
    print(f"QPS: {num_requests/elapsed_time:.2f}")
    
    assert len(results) == num_requests, "并发结果数量不匹配"
    assert all(len(r) > 0 for r in results), "部分并发结果为空"
    print("\n✅ 并发请求测试通过")


async def test_empty_results(client: SentenceRerankClient):
    """测试空结果处理"""
    print("\n" + "="*60)
    print("测试 5: 空结果处理")
    print("="*60)
    
    filtered_results = await client.filter_retrieval_results(
        question=TEST_QUESTION,
        retrieval_results=[],
        config=TEST_CONFIG,
    )
    
    assert filtered_results == [], "空结果处理不正确"
    print("✅ 空结果处理测试通过")


async def test_error_handling(client: SentenceRerankClient):
    """测试错误处理"""
    print("\n" + "="*60)
    print("测试 6: 错误处理")
    print("="*60)
    
    # 测试无效的检索结果格式
    try:
        await client.filter_retrieval_results(
            question=TEST_QUESTION,
            retrieval_results=[{"invalid": "format"}],
            config=TEST_CONFIG,
        )
        print("⚠️  无效格式未触发错误（可能被服务端处理）")
    except Exception as e:
        print(f"✅ 捕获到预期错误: {type(e).__name__}: {e}")
    
    print("✅ 错误处理测试完成")


async def main():
    """主测试函数"""
    print("\n" + "="*60)
    print("句子重排序服务测试")
    print("="*60)
    print("\n请确保服务已启动: python server.py --host 0.0.0.0 --port 8001")
    print("等待 5 秒后开始测试...\n")
    await asyncio.sleep(5)
    
    base_url = "http://localhost:8001"
    print(f"连接到服务: {base_url}\n")
    
    async with SentenceRerankClient(base_url=base_url) as client:
        # 运行所有测试
        await test_health_check(client)
        await test_single_filter(client)
        await test_batch_filter(client)
        await test_concurrent_requests(client)
        await test_empty_results(client)
        await test_error_handling(client)
    
    print("\n" + "="*60)
    print("所有测试完成！")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(main())

