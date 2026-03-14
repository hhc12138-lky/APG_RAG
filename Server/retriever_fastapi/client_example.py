"""
检索服务客户端示例

展示如何在实际应用中使用检索服务
"""

import requests
import asyncio
import aiohttp
import time
from typing import List, Dict, Any, Optional
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed


class RetrievalClient:
    """检索服务客户端（同步版本）"""
    
    def __init__(self, base_url: str = "http://127.0.0.1:5510", timeout: int = 30):
        """
        初始化客户端
        
        Args:
            base_url: 服务器地址
            timeout: 请求超时时间（秒）
        """
        self.base_url = base_url
        self.timeout = timeout
        self.retrieve_endpoint = f"{base_url}/retrieve"
        self.stats_endpoint = f"{base_url}/stats"
        self.health_endpoint = f"{base_url}/health"
    
    def retrieve(
        self, 
        queries: List[str], 
        topk: int = 3, 
        return_scores: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        检索文档
        
        Args:
            queries: 查询列表
            topk: 返回文档数量
            return_scores: 是否返回分数
            
        Returns:
            检索结果字典
        """
        payload = {
            "queries": queries,
            "topk": topk,
            "return_scores": return_scores
        }
        
        try:
            response = requests.post(
                self.retrieve_endpoint,
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"检索失败: {e}")
            return None
    
    def retrieve_single(
        self, 
        query: str, 
        topk: int = 3, 
        return_scores: bool = False
    ) -> Optional[List[Dict[str, Any]]]:
        """
        检索单个查询
        
        Args:
            query: 查询文本
            topk: 返回文档数量
            return_scores: 是否返回分数
            
        Returns:
            文档列表
        """
        result = self.retrieve([query], topk, return_scores)
        if result and "result" in result and len(result["result"]) > 0:
            return result["result"][0]
        return None
    
    def get_stats(self) -> Optional[Dict[str, Any]]:
        """获取服务统计信息"""
        try:
            response = requests.get(self.stats_endpoint, timeout=5)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"获取统计信息失败: {e}")
            return None
    
    def health_check(self) -> bool:
        """健康检查"""
        try:
            response = requests.get(self.health_endpoint, timeout=5)
            response.raise_for_status()
            return response.json().get("status") == "healthy"
        except:
            return False


class AsyncRetrievalClient:
    """检索服务客户端（异步版本）"""
    
    def __init__(self, base_url: str = "http://127.0.0.1:5510", timeout: int = 30):
        """
        初始化异步客户端
        
        Args:
            base_url: 服务器地址
            timeout: 请求超时时间（秒）
        """
        self.base_url = base_url
        self.timeout = timeout
        self.retrieve_endpoint = f"{base_url}/retrieve"
        self.stats_endpoint = f"{base_url}/stats"
        self.health_endpoint = f"{base_url}/health"
    
    async def retrieve(
        self, 
        queries: List[str], 
        topk: int = 3, 
        return_scores: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        异步检索文档
        
        Args:
            queries: 查询列表
            topk: 返回文档数量
            return_scores: 是否返回分数
            
        Returns:
            检索结果字典
        """
        payload = {
            "queries": queries,
            "topk": topk,
            "return_scores": return_scores
        }
        
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.retrieve_endpoint,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=self.timeout)
                ) as response:
                    response.raise_for_status()
                    return await response.json()
        except Exception as e:
            print(f"检索失败: {e}")
            return None
    
    async def retrieve_single(
        self, 
        query: str, 
        topk: int = 3, 
        return_scores: bool = False
    ) -> Optional[List[Dict[str, Any]]]:
        """
        异步检索单个查询
        
        Args:
            query: 查询文本
            topk: 返回文档数量
            return_scores: 是否返回分数
            
        Returns:
            文档列表
        """
        result = await self.retrieve([query], topk, return_scores)
        if result and "result" in result and len(result["result"]) > 0:
            return result["result"][0]
        return None
    
    async def get_stats(self) -> Optional[Dict[str, Any]]:
        """异步获取服务统计信息"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    self.stats_endpoint,
                    timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    response.raise_for_status()
                    return await response.json()
        except Exception as e:
            print(f"获取统计信息失败: {e}")
            return None
    
    async def health_check(self) -> bool:
        """异步健康检查"""
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(
                    self.health_endpoint,
                    timeout=aiohttp.ClientTimeout(total=5)
                ) as response:
                    response.raise_for_status()
                    result = await response.json()
                    return result.get("status") == "healthy"
        except:
            return False


class MultiThreadRetrievalClient:
    """多线程检索客户端（模拟实际应用场景）"""
    
    def __init__(
        self, 
        base_url: str = "http://127.0.0.1:5510", 
        max_workers: int = 20,
        timeout: int = 30
    ):
        """
        初始化多线程客户端
        
        Args:
            base_url: 服务器地址
            max_workers: 最大线程数
            timeout: 请求超时时间（秒）
        """
        self.client = RetrievalClient(base_url, timeout)
        self.max_workers = max_workers
    
    def retrieve_batch_parallel(
        self,
        queries: List[str],
        topk: int = 3,
        return_scores: bool = False
    ) -> List[Optional[List[Dict[str, Any]]]]:
        """
        并行检索多个查询（每个查询一个线程）
        
        Args:
            queries: 查询列表
            topk: 返回文档数量
            return_scores: 是否返回分数
            
        Returns:
            结果列表，每个元素对应一个查询的结果
        """
        results = [None] * len(queries)
        
        def retrieve_one(index, query):
            result = self.client.retrieve_single(query, topk, return_scores)
            return index, result
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(retrieve_one, i, query): i 
                for i, query in enumerate(queries)
            }
            
            for future in as_completed(futures):
                try:
                    index, result = future.result()
                    results[index] = result
                except Exception as e:
                    print(f"线程执行失败: {e}")
        
        return results


# ==================== 使用示例 ====================

def example_sync_single_query():
    """示例1：同步单个查询"""
    print("\n" + "="*60)
    print("示例1：同步单个查询")
    print("="*60)
    
    client = RetrievalClient(base_url="http://127.0.0.1:5510")
    
    # 健康检查
    if not client.health_check():
        print("❌ 服务不可用")
        return
    
    # 检索
    query = "which mode is used for short wave broadcast service"
    print(f"查询: {query}")
    
    start_time = time.time()
    docs = client.retrieve_single(query, topk=3, return_scores=True)
    elapsed_time = time.time() - start_time
    
    if docs:
        print(f"✅ 检索成功，耗时: {elapsed_time:.3f}秒")
        print(f"找到 {len(docs)} 个文档:")
        for i, doc in enumerate(docs, 1):
            if isinstance(doc, dict) and "document" in doc:
                content = doc["document"].get("contents", "")[:100]
                score = doc.get("score", "N/A")
                print(f"  {i}. 分数: {score:.4f}, 内容: {content}...")
            else:
                content = doc.get("contents", "")[:100]
                print(f"  {i}. 内容: {content}...")
    else:
        print("❌ 检索失败")


def example_sync_batch_query():
    """示例2：同步批量查询"""
    print("\n" + "="*60)
    print("示例2：同步批量查询")
    print("="*60)
    
    client = RetrievalClient(base_url="http://127.0.0.1:5510")
    
    queries = [
        "which mode is used for short wave broadcast service",
        "when is the last time the philadelphia won the superbowl",
        "cast of law & order special victim unit",
    ]
    
    print(f"查询数量: {len(queries)}")
    
    start_time = time.time()
    result = client.retrieve(queries, topk=3, return_scores=False)
    elapsed_time = time.time() - start_time
    
    if result and "result" in result:
        print(f"✅ 检索成功，耗时: {elapsed_time:.3f}秒")
        print(f"平均每个查询: {elapsed_time/len(queries):.3f}秒")
        for i, docs in enumerate(result["result"]):
            print(f"  查询 {i+1}: 找到 {len(docs)} 个文档")
    else:
        print("❌ 检索失败")


async def example_async_concurrent():
    """示例3：异步并发查询"""
    print("\n" + "="*60)
    print("示例3：异步并发查询")
    print("="*60)
    
    client = AsyncRetrievalClient(base_url="http://127.0.0.1:5510")
    
    queries = [
        "which mode is used for short wave broadcast service",
        "when is the last time the philadelphia won the superbowl",
        "cast of law & order special victim unit",
        "who sang the song good morning good morning",
        "when was the first star wars film released",
    ]
    
    print(f"并发查询数量: {len(queries)}")
    
    start_time = time.time()
    
    # 并发执行所有查询
    tasks = [client.retrieve_single(query, topk=3) for query in queries]
    results = await asyncio.gather(*tasks)
    
    elapsed_time = time.time() - start_time
    
    success_count = sum(1 for r in results if r is not None)
    print(f"✅ 完成，耗时: {elapsed_time:.3f}秒")
    print(f"成功: {success_count}/{len(queries)}")
    print(f"平均每个查询: {elapsed_time/len(queries):.3f}秒")


def example_multithread_concurrent():
    """示例4：多线程并发查询（模拟实际场景）"""
    print("\n" + "="*60)
    print("示例4：多线程并发查询")
    print("="*60)
    
    client = MultiThreadRetrievalClient(
        base_url="http://127.0.0.1:5510",
        max_workers=20
    )
    
    queries = [
        "which mode is used for short wave broadcast service",
        "when is the last time the philadelphia won the superbowl",
        "cast of law & order special victim unit",
        "who sang the song good morning good morning",
        "when was the first star wars film released",
        "who wrote the book the origin of species",
        "what is the capital of australia",
        "when did the first world war start",
        "who invented the telephone",
        "what is the largest ocean in the world",
    ] * 3  # 30个查询
    
    print(f"查询数量: {len(queries)}")
    print(f"线程数: {client.max_workers}")
    
    start_time = time.time()
    results = client.retrieve_batch_parallel(queries, topk=3)
    elapsed_time = time.time() - start_time
    
    success_count = sum(1 for r in results if r is not None)
    print(f"✅ 完成，耗时: {elapsed_time:.3f}秒")
    print(f"成功: {success_count}/{len(queries)}")
    print(f"吞吐量: {len(queries)/elapsed_time:.2f} 查询/秒")
    print(f"每分钟处理: {len(queries)/elapsed_time*60:.2f} 查询/分钟")


def example_with_stats_monitoring():
    """示例5：带统计监控的查询"""
    print("\n" + "="*60)
    print("示例5：带统计监控的查询")
    print("="*60)
    
    client = RetrievalClient(base_url="http://127.0.0.1:5510")
    
    # 查询前的统计
    stats_before = client.get_stats()
    if stats_before:
        print("查询前统计:")
        print(f"  总请求数: {stats_before['stats']['total_requests']}")
        print(f"  总查询数: {stats_before['stats']['total_queries']}")
        print(f"  批次数: {stats_before['stats']['batch_count']}")
        print(f"  队列大小: {stats_before['queue_size']}")
    
    # 执行查询
    queries = ["test query"] * 10
    print(f"\n执行 {len(queries)} 个查询...")
    result = client.retrieve(queries, topk=3)
    
    # 查询后的统计
    time.sleep(0.5)  # 等待统计更新
    stats_after = client.get_stats()
    if stats_after:
        print("\n查询后统计:")
        print(f"  总请求数: {stats_after['stats']['total_requests']}")
        print(f"  总查询数: {stats_after['stats']['total_queries']}")
        print(f"  批次数: {stats_after['stats']['batch_count']}")
        print(f"  队列大小: {stats_after['queue_size']}")
        
        if stats_before:
            print("\n增量:")
            print(f"  新增请求: {stats_after['stats']['total_requests'] - stats_before['stats']['total_requests']}")
            print(f"  新增查询: {stats_after['stats']['total_queries'] - stats_before['stats']['total_queries']}")
            print(f"  新增批次: {stats_after['stats']['batch_count'] - stats_before['stats']['batch_count']}")


# ==================== 主函数 ====================

def main():
    """运行所有示例"""
    print("\n" + "="*60)
    print("检索服务客户端使用示例")
    print("="*60)
    
    # 示例1：同步单个查询
    example_sync_single_query()
    
    # 示例2：同步批量查询
    example_sync_batch_query()
    
    # 示例3：异步并发查询
    asyncio.run(example_async_concurrent())
    
    # 示例4：多线程并发查询
    example_multithread_concurrent()
    
    # 示例5：带统计监控的查询
    example_with_stats_monitoring()
    
    print("\n" + "="*60)
    print("所有示例完成！")
    print("="*60)


if __name__ == "__main__":
    # 运行所有示例
    main()
    
    # 或者单独运行某个示例：
    # example_sync_single_query()
    # example_multithread_concurrent()
    # asyncio.run(example_async_concurrent())

