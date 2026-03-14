"""
Retriever API 测试程序

本程序演示了如何使用Retriever模块的FastAPI服务，包括：
1. 同步请求（单个和批量）
2. 异步请求（单个和批量）
3. 错误处理
4. 结果解析

使用方法：
1. 确保Retriever服务已启动（默认地址：http://127.0.0.1:8000）
2. 运行本程序：python test_retriever_api.py
"""

import requests
import asyncio
import aiohttp
import time
from typing import List, Dict, Any, Optional
import json


IP = "127.0.0.1"
PORT = "5510"

# ==================== 配置参数 ====================
# 服务地址和端口（根据实际部署情况修改）
API_BASE_URL = f"http://{IP}:{PORT}"
RETRIEVE_ENDPOINT = f"{API_BASE_URL}/retrieve"

# 请求超时时间（秒）
REQUEST_TIMEOUT = 30


# ==================== 同步请求示例 ====================

def single_query_sync(query: str, topk: int = 3, return_scores: bool = False) -> Dict[str, Any]:
    """
    同步方式：发送单个查询请求
    
    参数:
        query: 查询文本
        topk: 返回的文档数量
        return_scores: 是否返回相似度分数
    
    返回:
        包含检索结果的字典
    """
    print(f"\n{'='*60}")
    print(f"【同步请求】单个查询")
    print(f"{'='*60}")
    print(f"查询: {query}")
    print(f"TopK: {topk}")
    
    # 构建请求payload
    payload = {
        "queries": [query],  # 注意：即使是单个查询，也需要放在列表中
        "topk": topk,
        "return_scores": return_scores
    }
    
    try:
        # 发送POST请求
        start_time = time.time()
        response = requests.post(
            RETRIEVE_ENDPOINT,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )
        elapsed_time = time.time() - start_time
        
        # 检查响应状态
        response.raise_for_status()  # 如果状态码不是200，会抛出异常
        
        # 解析JSON响应
        result = response.json()
        
        print(f"响应时间: {elapsed_time:.3f}秒")
        print(f"状态码: {response.status_code}")
        
        # 解析并打印结果
        if result.get("result") and len(result["result"]) > 0:
            query_results = result["result"][0]  # 第一个（也是唯一的）查询结果
            
            print(f"\n检索到 {len(query_results)} 个文档:")
            for i, doc in enumerate(query_results, 1):
                if return_scores:
                    # 如果返回了分数，文档在 'document' 字段中
                    doc_data = doc.get("document", doc)
                    score = doc.get("score", "N/A")
                    print(f"\n  文档 {i} (分数: {score:.4f}):")
                else:
                    doc_data = doc
                    print(f"\n  文档 {i}:")
                
                # 只显示正文的前100个字符
                text = doc_data.get('contents', 'N/A')
                text_preview = text[:100] + "..." if len(text) > 100 else text
                print(f"    正文预览: {text_preview}")
        
        return result
        
    except requests.exceptions.Timeout:
        print(f"❌ 请求超时（超过{REQUEST_TIMEOUT}秒）")
        return None
    except requests.exceptions.ConnectionError:
        print(f"❌ 连接错误：无法连接到服务 {RETRIEVE_ENDPOINT}")
        print("   请确保Retriever服务已启动")
        return None
    except requests.exceptions.HTTPError as e:
        print(f"❌ HTTP错误: {e}")
        print(f"   响应内容: {response.text}")
        return None
    except Exception as e:
        print(f"❌ 发生错误: {type(e).__name__}: {e}")
        return None


def batch_query_sync(queries: List[str], topk: int = 3, return_scores: bool = False) -> Optional[Dict[str, Any]]:
    """
    同步方式：发送批量查询请求
    
    参数:
        queries: 查询文本列表
        topk: 每个查询返回的文档数量
        return_scores: 是否返回相似度分数
    
    返回:
        包含所有查询结果的字典
    """
    print(f"\n{'='*60}")
    print(f"【同步请求】批量查询")
    print(f"{'='*60}")
    print(f"查询数量: {len(queries)}")
    print(f"TopK: {topk}")
    
    # 构建请求payload
    payload = {
        "queries": queries,
        "topk": topk,
        "return_scores": return_scores
    }
    
    try:
        # 发送POST请求
        start_time = time.time()
        response = requests.post(
            RETRIEVE_ENDPOINT,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )
        elapsed_time = time.time() - start_time
        
        # 检查响应状态
        response.raise_for_status()
        
        # 解析JSON响应
        result = response.json()
        
        print(f"总响应时间: {elapsed_time:.3f}秒")
        print(f"平均每个查询: {elapsed_time/len(queries):.3f}秒")
        print(f"状态码: {response.status_code}")
        
        # 解析并打印结果摘要
        if result.get("result"):
            print(f"\n检索结果摘要:")
            for i, query_results in enumerate(result["result"]):
                print(f"  查询 {i+1}: '{queries[i]}' -> {len(query_results)} 个文档")
        
        return result
        
    except requests.exceptions.Timeout:
        print(f"❌ 请求超时（超过{REQUEST_TIMEOUT}秒）")
        return None
    except requests.exceptions.ConnectionError:
        print(f"❌ 连接错误：无法连接到服务 {RETRIEVE_ENDPOINT}")
        return None
    except requests.exceptions.HTTPError as e:
        print(f"❌ HTTP错误: {e}")
        print(f"   响应内容: {response.text}")
        return None
    except Exception as e:
        print(f"❌ 发生错误: {type(e).__name__}: {e}")
        return None


# ==================== 异步请求示例 ====================

async def single_query_async(
    session: aiohttp.ClientSession,
    query: str,
    topk: int = 3,
    return_scores: bool = False
) -> Optional[Dict[str, Any]]:
    """
    异步方式：发送单个查询请求
    
    参数:
        session: aiohttp客户端会话
        query: 查询文本
        topk: 返回的文档数量
        return_scores: 是否返回相似度分数
    
    返回:
        包含检索结果的字典
    """
    payload = {
        "queries": [query],
        "topk": topk,
        "return_scores": return_scores
    }
    
    try:
        async with session.post(
            RETRIEVE_ENDPOINT,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
        ) as response:
            response.raise_for_status()
            result = await response.json()
            return result
    except asyncio.TimeoutError:
        print(f"❌ 请求超时: {query[:50]}...")
        return None
    except aiohttp.ClientError as e:
        print(f"❌ 客户端错误: {e}")
        return None
    except Exception as e:
        print(f"❌ 发生错误: {type(e).__name__}: {e}")
        return None


async def batch_query_async(
    queries: List[str],
    topk: int = 3,
    return_scores: bool = False,
    concurrent_limit: int = 10
) -> List[Optional[Dict[str, Any]]]:
    """
    异步方式：并发发送多个查询请求
    
    参数:
        queries: 查询文本列表
        topk: 每个查询返回的文档数量
        return_scores: 是否返回相似度分数
        concurrent_limit: 最大并发数（使用信号量控制）
    
    返回:
        结果列表，每个元素对应一个查询的结果
    """
    print(f"\n{'='*60}")
    print(f"【异步请求】并发批量查询")
    print(f"{'='*60}")
    print(f"查询数量: {len(queries)}")
    print(f"TopK: {topk}")
    print(f"最大并发数: {concurrent_limit}")
    
    # 创建信号量以限制并发数
    semaphore = asyncio.Semaphore(concurrent_limit)
    
    async def query_with_semaphore(query: str):
        """带信号量控制的查询函数"""
        async with semaphore:
            async with aiohttp.ClientSession() as session:
                return await single_query_async(session, query, topk, return_scores)
    
    # 记录开始时间
    start_time = time.time()
    
    # 创建所有任务
    tasks = [query_with_semaphore(query) for query in queries]
    
    # 并发执行所有任务
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    elapsed_time = time.time() - start_time
    
    print(f"总响应时间: {elapsed_time:.3f}秒")
    print(f"平均每个查询: {elapsed_time/len(queries):.3f}秒")
    print(f"吞吐量: {len(queries)/elapsed_time:.2f} 查询/秒")
    
    # 统计成功和失败的数量
    success_count = sum(1 for r in results if r is not None and not isinstance(r, Exception))
    fail_count = len(results) - success_count
    
    print(f"成功: {success_count}, 失败: {fail_count}")
    
    return results


async def batch_query_async_single_request(
    queries: List[str],
    topk: int = 3,
    return_scores: bool = False
) -> Optional[Dict[str, Any]]:
    """
    异步方式：使用单个请求发送批量查询（推荐方式，效率最高）
    
    这种方式将多个查询打包在一个请求中，比并发多个请求更高效。
    
    参数:
        queries: 查询文本列表
        topk: 每个查询返回的文档数量
        return_scores: 是否返回相似度分数
    
    返回:
        包含所有查询结果的字典
    """
    print(f"\n{'='*60}")
    print(f"【异步请求】单请求批量查询（推荐）")
    print(f"{'='*60}")
    print(f"查询数量: {len(queries)}")
    print(f"TopK: {topk}")
    
    payload = {
        "queries": queries,
        "topk": topk,
        "return_scores": return_scores
    }
    
    try:
        start_time = time.time()
        async with aiohttp.ClientSession() as session:
            async with session.post(
                RETRIEVE_ENDPOINT,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
            ) as response:
                response.raise_for_status()
                result = await response.json()
        
        elapsed_time = time.time() - start_time
        
        print(f"总响应时间: {elapsed_time:.3f}秒")
        print(f"平均每个查询: {elapsed_time/len(queries):.3f}秒")
        print(f"吞吐量: {len(queries)/elapsed_time:.2f} 查询/秒")
        
        return result
        
    except asyncio.TimeoutError:
        print(f"❌ 请求超时（超过{REQUEST_TIMEOUT}秒）")
        return None
    except aiohttp.ClientError as e:
        print(f"❌ 客户端错误: {e}")
        return None
    except Exception as e:
        print(f"❌ 发生错误: {type(e).__name__}: {e}")
        return None


# ==================== 结果解析工具函数 ====================

def parse_retrieval_result(result: Dict[str, Any], query_index: int = 0) -> List[Dict[str, Any]]:
    """
    解析检索结果，提取文档信息
    
    参数:
        result: API返回的结果字典
        query_index: 查询索引（当有多个查询时）
    
    返回:
        文档列表，每个文档包含id、title、text、score（如果有）等信息
    """
    if not result or "result" not in result:
        return []
    
    query_results = result["result"][query_index]
    parsed_docs = []
    
    for doc in query_results:
        # 判断是否包含分数
        if "document" in doc:
            doc_data = doc["document"]
            score = doc.get("score")
        else:
            doc_data = doc
            score = None
        
        parsed_doc = {
            "id": doc_data.get("id"),
            "title": doc_data.get("title"),
            "text": doc_data.get("text"),
            "contents": doc_data.get("contents"),
            "score": score
        }
        parsed_docs.append(parsed_doc)
    
    return parsed_docs


def save_results_to_file(result: Dict[str, Any], filename: str = "retrieval_results.json"):
    """
    将检索结果保存到JSON文件
    
    参数:
        result: API返回的结果字典
        filename: 保存的文件名
    """
    try:
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"✅ 结果已保存到: {filename}")
    except Exception as e:
        print(f"❌ 保存文件失败: {e}")


# ==================== 性能测试 ====================

def performance_comparison(queries: List[str], topk: int = 3):
    """
    性能对比：同步批量请求 vs 异步批量请求
    
    参数:
        queries: 查询文本列表
        topk: 每个查询返回的文档数量
    """
    print(f"\n{'='*60}")
    print(f"【性能对比测试】")
    print(f"{'='*60}")
    print(f"测试查询数量: {len(queries)}")
    
    # 同步方式
    print("\n1. 同步批量请求:")
    sync_start = time.time()
    sync_result = batch_query_sync(queries, topk=topk)
    sync_time = time.time() - sync_start
    
    # 异步方式（单请求批量）
    print("\n2. 异步单请求批量（推荐）:")
    async_start = time.time()
    async_result = asyncio.run(batch_query_async_single_request(queries, topk=topk))
    async_time = time.time() - async_start
    
    # 打印对比结果
    print(f"\n{'='*60}")
    print(f"性能对比结果:")
    print(f"  同步方式: {sync_time:.3f}秒")
    print(f"  异步方式: {async_time:.3f}秒")
    if sync_time > 0:
        speedup = sync_time / async_time if async_time > 0 else 0
        print(f"  加速比: {speedup:.2f}x")
    print(f"{'='*60}")


# ==================== 主测试函数 ====================

def main():
    """
    主测试函数：运行所有测试示例
    """
    print("\n" + "="*60)
    print("Retriever API 测试程序")
    print("="*60)
    print(f"服务地址: {RETRIEVE_ENDPOINT}")
    print("\n请确保Retriever服务已启动！")
    print("="*60)
    
    # 测试查询示例
    test_queries = [
        "which mode is used for short wave broadcast service",
        "when is the last time the philadelphia won the superbowl",
        "cast of law & order special victim unit",
    ]
    
    # ========== 测试1: 同步单个查询 ==========
    print("\n\n【测试1】同步单个查询（不返回分数）")
    result1 = single_query_sync(
        query=test_queries[0],
        topk=3,
        return_scores=False
    )
    
    # ========== 测试2: 同步单个查询（返回分数） ==========
    print("\n\n【测试2】同步单个查询（返回分数）")
    result2 = single_query_sync(
        query=test_queries[0],
        topk=3,
        return_scores=True
    )
    
    # ========== 测试3: 同步批量查询 ==========
    print("\n\n【测试3】同步批量查询")
    result3 = batch_query_sync(
        queries=test_queries[:3],  # 使用前3个查询
        topk=3,
        return_scores=True
    )
    
    # ========== 测试4: 异步单请求批量查询 ==========
    print("\n\n【测试4】异步单请求批量查询（推荐方式）")
    result4 = asyncio.run(
        batch_query_async_single_request(
            queries=test_queries[:3],
            topk=3,
            return_scores=True
        )
    )
    
    # ========== 测试5: 异步并发多个请求 ==========
    print("\n\n【测试5】异步并发多个请求")
    result5 = asyncio.run(
        batch_query_async(
            queries=test_queries[:3],
            topk=3,
            return_scores=False,
            concurrent_limit=5  # 最多5个并发请求
        )
    )

    
    # ========== 测试7: 性能对比 ==========
    print("\n\n【测试7】性能对比（同步 vs 异步）")
    performance_comparison(
        queries=test_queries[:5],
        topk=3
    )
    
    # ========== 测试8: 保存结果到文件 ==========
    print("\n\n【测试8】保存结果到文件")
    if result3:
        save_results_to_file(result3, "test_retrieval_results.json")
    
    print("\n" + "="*60)
    print("所有测试完成！")
    print("="*60)




# ==================== 高并发测试 ====================

def test_high_concurrency_single_queries(
    num_requests: int = 40,
    num_threads: int = 20,
    topk: int = 3,
    return_scores: bool = False
):
    """
    测试高并发单一查询请求（模拟真实场景）
    
    模拟场景：一个客户端启动多个线程，在短时间内同时发送多个单一查询请求
    
    参数:
        num_requests: 总请求数（20-40个）
        num_threads: 线程数（模拟并发）
        topk: 每个查询返回的文档数
        return_scores: 是否返回分数
    """
    import threading
    from queue import Queue
    
    print(f"\n{'='*80}")
    print(f"【高并发测试】单一查询请求")
    print(f"{'='*80}")
    print(f"测试配置:")
    print(f"  - 总请求数: {num_requests}")
    print(f"  - 并发线程数: {num_threads}")
    print(f"  - TopK: {topk}")
    print(f"  - 服务地址: {RETRIEVE_ENDPOINT}")
    print(f"{'='*80}\n")
    
    # 准备测试查询
    test_queries = [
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
    ]
    
    # 创建请求列表（每个请求是单一查询）
    requests_list = []
    for i in range(num_requests):
        query = test_queries[i % len(test_queries)]
        requests_list.append({
            "id": i,
            "query": query,
            "topk": topk,
            "return_scores": return_scores
        })
    
    # 用于收集结果
    results_queue = Queue()
    errors_queue = Queue()
    
    def worker():
        """工作线程函数"""
        while True:
            try:
                req = requests_list.pop(0) if requests_list else None
                if req is None:
                    break
            except IndexError:
                break
            
            req_id = req["id"]
            query = req["query"]
            
            # 构建payload（单一查询）
            payload = {
                "queries": [query],  # 单一查询
                "topk": req["topk"],
                "return_scores": req["return_scores"]
            }
            
            start_time = time.time()
            try:
                response = requests.post(
                    RETRIEVE_ENDPOINT,
                    json=payload,
                    timeout=REQUEST_TIMEOUT
                )
                elapsed_time = time.time() - start_time
                
                response.raise_for_status()
                result = response.json()
                
                results_queue.put({
                    "id": req_id,
                    "query": query,
                    "elapsed_time": elapsed_time,
                    "status": "success",
                    "num_results": len(result.get("result", [[]])[0])
                })
                
            except Exception as e:
                elapsed_time = time.time() - start_time
                errors_queue.put({
                    "id": req_id,
                    "query": query,
                    "elapsed_time": elapsed_time,
                    "error": str(e)
                })
    
    # 启动测试
    print(f"开始发送 {num_requests} 个并发请求...")
    test_start_time = time.time()
    
    # 创建并启动线程
    threads = []
    for i in range(num_threads):
        t = threading.Thread(target=worker)
        t.start()
        threads.append(t)
    
    # 等待所有线程完成
    for t in threads:
        t.join()
    
    test_elapsed_time = time.time() - test_start_time
    
    # 收集结果
    results = []
    while not results_queue.empty():
        results.append(results_queue.get())
    
    errors = []
    while not errors_queue.empty():
        errors.append(errors_queue.get())
    
    # 统计分析
    print(f"\n{'='*80}")
    print(f"测试完成！")
    print(f"{'='*80}")
    print(f"总体统计:")
    print(f"  - 总请求数: {num_requests}")
    print(f"  - 成功: {len(results)}")
    print(f"  - 失败: {len(errors)}")
    print(f"  - 成功率: {len(results)/num_requests*100:.2f}%")
    print(f"  - 总耗时: {test_elapsed_time:.3f}秒")
    print(f"  - 吞吐量: {num_requests/test_elapsed_time:.2f} 请求/秒")
    print(f"  - 每分钟处理: {num_requests/test_elapsed_time*60:.2f} 请求/分钟")
    
    if results:
        response_times = [r["elapsed_time"] for r in results]
        print(f"\n响应时间统计:")
        print(f"  - 最小: {min(response_times):.3f}秒")
        print(f"  - 最大: {max(response_times):.3f}秒")
        print(f"  - 平均: {sum(response_times)/len(response_times):.3f}秒")
        print(f"  - 中位数: {sorted(response_times)[len(response_times)//2]:.3f}秒")
    
    if errors:
        print(f"\n错误详情:")
        for err in errors[:5]:  # 只显示前5个错误
            print(f"  - 请求 {err['id']}: {err['error']}")
    
    # 判断是否满足要求
    print(f"\n{'='*80}")
    requests_per_minute = num_requests/test_elapsed_time*60
    if requests_per_minute >= 50 and len(results)/num_requests >= 0.95:
        print(f"✅ 测试通过！")
        print(f"   - 每分钟处理能力: {requests_per_minute:.2f} 请求/分钟 (要求: ≥50)")
        print(f"   - 成功率: {len(results)/num_requests*100:.2f}% (要求: ≥95%)")
    else:
        print(f"❌ 测试未通过！")
        if requests_per_minute < 50:
            print(f"   - 每分钟处理能力不足: {requests_per_minute:.2f} < 50")
        if len(results)/num_requests < 0.95:
            print(f"   - 成功率不足: {len(results)/num_requests*100:.2f}% < 95%")
    print(f"{'='*80}\n")
    
    return {
        "total_requests": num_requests,
        "success": len(results),
        "failed": len(errors),
        "total_time": test_elapsed_time,
        "requests_per_minute": requests_per_minute,
        "results": results,
        "errors": errors
    }


async def test_high_concurrency_async(
    num_requests: int = 40,
    concurrent_limit: int = 20,
    topk: int = 3,
    return_scores: bool = False
):
    """
    异步方式测试高并发（使用asyncio）
    
    参数:
        num_requests: 总请求数
        concurrent_limit: 最大并发数
        topk: 每个查询返回的文档数
        return_scores: 是否返回分数
    """
    print(f"\n{'='*80}")
    print(f"【高并发测试 - 异步版本】单一查询请求")
    print(f"{'='*80}")
    print(f"测试配置:")
    print(f"  - 总请求数: {num_requests}")
    print(f"  - 最大并发数: {concurrent_limit}")
    print(f"  - TopK: {topk}")
    print(f"  - 服务地址: {RETRIEVE_ENDPOINT}")
    print(f"{'='*80}\n")
    
    # 准备测试查询
    test_queries = [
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
    ]
    
    # 创建信号量控制并发
    semaphore = asyncio.Semaphore(concurrent_limit)
    
    async def send_single_query(session, query_id, query):
        """发送单一查询"""
        async with semaphore:
            payload = {
                "queries": [query],
                "topk": topk,
                "return_scores": return_scores
            }
            
            start_time = time.time()
            try:
                async with session.post(
                    RETRIEVE_ENDPOINT,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT)
                ) as response:
                    response.raise_for_status()
                    result = await response.json()
                    elapsed_time = time.time() - start_time
                    
                    return {
                        "id": query_id,
                        "query": query,
                        "elapsed_time": elapsed_time,
                        "status": "success",
                        "num_results": len(result.get("result", [[]])[0])
                    }
            except Exception as e:
                elapsed_time = time.time() - start_time
                return {
                    "id": query_id,
                    "query": query,
                    "elapsed_time": elapsed_time,
                    "status": "error",
                    "error": str(e)
                }
    
    # 开始测试
    print(f"开始发送 {num_requests} 个异步并发请求...")
    test_start_time = time.time()
    
    async with aiohttp.ClientSession() as session:
        tasks = []
        for i in range(num_requests):
            query = test_queries[i % len(test_queries)]
            task = send_single_query(session, i, query)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks)
    
    test_elapsed_time = time.time() - test_start_time
    
    # 统计分析
    success_results = [r for r in results if r["status"] == "success"]
    error_results = [r for r in results if r["status"] == "error"]
    
    print(f"\n{'='*80}")
    print(f"测试完成！")
    print(f"{'='*80}")
    print(f"总体统计:")
    print(f"  - 总请求数: {num_requests}")
    print(f"  - 成功: {len(success_results)}")
    print(f"  - 失败: {len(error_results)}")
    print(f"  - 成功率: {len(success_results)/num_requests*100:.2f}%")
    print(f"  - 总耗时: {test_elapsed_time:.3f}秒")
    print(f"  - 吞吐量: {num_requests/test_elapsed_time:.2f} 请求/秒")
    print(f"  - 每分钟处理: {num_requests/test_elapsed_time*60:.2f} 请求/分钟")
    
    if success_results:
        response_times = [r["elapsed_time"] for r in success_results]
        print(f"\n响应时间统计:")
        print(f"  - 最小: {min(response_times):.3f}秒")
        print(f"  - 最大: {max(response_times):.3f}秒")
        print(f"  - 平均: {sum(response_times)/len(response_times):.3f}秒")
        print(f"  - 中位数: {sorted(response_times)[len(response_times)//2]:.3f}秒")
    
    if error_results:
        print(f"\n错误详情:")
        for err in error_results[:5]:
            print(f"  - 请求 {err['id']}: {err.get('error', 'Unknown error')}")
    
    # 判断是否满足要求
    print(f"\n{'='*80}")
    requests_per_minute = num_requests/test_elapsed_time*60
    if requests_per_minute >= 50 and len(success_results)/num_requests >= 0.95:
        print(f"✅ 测试通过！")
        print(f"   - 每分钟处理能力: {requests_per_minute:.2f} 请求/分钟 (要求: ≥50)")
        print(f"   - 成功率: {len(success_results)/num_requests*100:.2f}% (要求: ≥95%)")
    else:
        print(f"❌ 测试未通过！")
        if requests_per_minute < 50:
            print(f"   - 每分钟处理能力不足: {requests_per_minute:.2f} < 50")
        if len(success_results)/num_requests < 0.95:
            print(f"   - 成功率不足: {len(success_results)/num_requests*100:.2f}% < 95%")
    print(f"{'='*80}\n")
    
    return {
        "total_requests": num_requests,
        "success": len(success_results),
        "failed": len(error_results),
        "total_time": test_elapsed_time,
        "requests_per_minute": requests_per_minute,
        "results": success_results,
        "errors": error_results
    }


def stress_test_progressive(
    start_requests: int = 10,
    max_requests: int = 50,
    step: int = 10,
    num_threads: int = 20,
    topk: int = 3
):
    """
    渐进式压力测试：逐步增加请求数，找到系统瓶颈
    
    参数:
        start_requests: 起始请求数
        max_requests: 最大请求数
        step: 每次增加的请求数
        num_threads: 并发线程数
        topk: 每个查询返回的文档数
    """
    print(f"\n{'='*80}")
    print(f"【渐进式压力测试】")
    print(f"{'='*80}")
    print(f"测试配置:")
    print(f"  - 起始请求数: {start_requests}")
    print(f"  - 最大请求数: {max_requests}")
    print(f"  - 步长: {step}")
    print(f"  - 并发线程数: {num_threads}")
    print(f"{'='*80}\n")
    
    results_summary = []
    
    for num_requests in range(start_requests, max_requests + 1, step):
        print(f"\n{'='*60}")
        print(f"测试 {num_requests} 个并发请求...")
        print(f"{'='*60}")
        
        result = test_high_concurrency_single_queries(
            num_requests=num_requests,
            num_threads=num_threads,
            topk=topk,
            return_scores=False
        )
        
        results_summary.append({
            "num_requests": num_requests,
            "success_rate": result["success"] / result["total_requests"] * 100,
            "requests_per_minute": result["requests_per_minute"],
            "total_time": result["total_time"]
        })
        
        # 等待一下，让服务器恢复
        print("等待5秒后继续下一轮测试...")
        time.sleep(5)
    
    # 打印总结
    print(f"\n{'='*80}")
    print(f"渐进式压力测试总结")
    print(f"{'='*80}")
    print(f"{'请求数':<10} {'成功率':<10} {'请求/分钟':<15} {'总耗时(秒)':<15}")
    print(f"{'-'*80}")
    for r in results_summary:
        print(f"{r['num_requests']:<10} {r['success_rate']:<10.2f}% {r['requests_per_minute']:<15.2f} {r['total_time']:<15.3f}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    # 运行主测试函数
    # main()
    
    # # 单独测试同步单个查询 同时计算一下时间
    # import time
    # start_time = time.time()
    # single_query_sync("which mode is used for short wave broadcast service", topk=5, return_scores=False)
    # end_time = time.time()
    # print(f"Time taken: {end_time - start_time:.3f} seconds")
    # '''
    # which mode is used for short wave broadcast service 
    # 这个问题，使用e5-base-v2，wiki-18，e5_flat.index进行检索，对应的检索id，正确的应该是：
    # 4324760
    # 4324756
    # 4324759
    # 4324758
    # 20615901
    # '''
    
    # # 单独测试异步批量查询
    # queries = ["查询1", "查询2", "查询3"]
    # result = asyncio.run(batch_query_async_single_request(queries, topk=3))
    # if result:
    #     print(json.dumps(result, ensure_ascii=False, indent=2))
    
    # ==================== 高并发测试 ====================
    
    # # 测试1: 同步方式高并发测试（20个请求）
    # print("\n" + "="*80)
    # print("开始高并发测试...")
    # print("="*80)
    
    # 测试20个并发请求
    test_high_concurrency_single_queries(
        num_requests=20,
        num_threads=10,
        topk=3,
        return_scores=False
    )
    
    # # 测试40个并发请求
    # test_high_concurrency_single_queries(
    #     num_requests=40,
    #     num_threads=20,
    #     topk=3,
    #     return_scores=False
    # )
    
    # # 测试2: 异步方式高并发测试
    # asyncio.run(test_high_concurrency_async(
    #     num_requests=40,
    #     concurrent_limit=20,
    #     topk=3,
    #     return_scores=False
    # ))
    
    # # 测试3: 渐进式压力测试（可选，用于找到系统极限）
    # stress_test_progressive(
    #     start_requests=10,
    #     max_requests=50,
    #     step=10,
    #     num_threads=20,
    #     topk=3
    # )

