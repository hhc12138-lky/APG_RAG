"""
客户端连接器测试脚本

用于测试客户端连接器的各项功能。
"""

import sys
sys.path.append("/root/mount/ReasoningRAG/APG_RAG")

import asyncio
from Server.sentence_rerank_server.client import SentenceRerankClient, create_client


async def test_basic_usage():
    """测试基本使用"""
    print("="*60)
    print("测试 1: 基本使用（上下文管理器）")
    print("="*60)
    
    async with SentenceRerankClient(base_url="http://localhost:8001") as client:
        health = await client.health_check()
        print(f"服务状态: {health}")
        
        filtered = await client.filter_retrieval_results(
            question="What is AI?",
            retrieval_results=[
                {
                    "id": "1",
                    "contents": "Artificial Intelligence\nAI is the simulation of human intelligence."
                }
            ],
        )
        print(f"过滤结果数量: {len(filtered)}")
    
    print("✅ 基本使用测试通过\n")


async def test_manual_connection():
    """测试手动连接管理"""
    print("="*60)
    print("测试 2: 手动连接管理")
    print("="*60)
    
    client = SentenceRerankClient(base_url="http://localhost:8001")
    await client.connect()
    
    try:
        health = await client.health_check()
        print(f"服务状态: {health}")
    finally:
        await client.close()
    
    print("✅ 手动连接管理测试通过\n")


async def test_create_client_helper():
    """测试便捷函数"""
    print("="*60)
    print("测试 3: 便捷函数 create_client")
    print("="*60)
    
    client = await create_client(base_url="http://localhost:8001")
    try:
        health = await client.health_check()
        print(f"服务状态: {health}")
    finally:
        await client.close()
    
    print("✅ 便捷函数测试通过\n")


async def main():
    """主函数"""
    print("\n客户端连接器测试")
    print("请确保服务已启动: python server.py --host 0.0.0.0 --port 8001\n")
    
    await asyncio.sleep(2)
    
    await test_basic_usage()
    await test_manual_connection()
    await test_create_client_helper()
    
    print("所有客户端测试完成！")


if __name__ == "__main__":
    asyncio.run(main())

