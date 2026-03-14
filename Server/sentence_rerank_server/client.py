"""
句子重排序服务客户端连接器

提供异步客户端接口，用于连接和调用句子重排序服务。
"""

import sys
sys.path.append("/root/mount/ReasoningRAG/APG_RAG")

from typing import List, Dict, Any, Optional
import httpx
import asyncio
from contextlib import asynccontextmanager
import json


class SentenceRerankClient:
    """
    句子重排序服务客户端
    
    提供异步接口连接句子重排序服务，支持本地和远程服务。
    """
    
    def __init__(
        self,
        base_url: str = "http://localhost:8001",
        timeout: float = 300.0,  # 5分钟超时
        max_retries: int = 3,
    ):
        """
        初始化客户端
        
        :param base_url: 服务基础URL，例如 "http://localhost:8001" 或 "http://192.168.1.100:8001"
        :param timeout: 请求超时时间（秒）
        :param max_retries: 最大重试次数
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: Optional[httpx.AsyncClient] = None
    
    async def __aenter__(self):
        """异步上下文管理器入口"""
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """异步上下文管理器出口"""
        await self.close()
    
    async def connect(self):
        """创建 HTTP 客户端连接"""
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(
                    connect=10.0,  # 连接超时 10 秒
                    read=self.timeout,  # 读取超时使用配置的值
                    write=30.0,  # 写入超时 30 秒
                    pool=10.0,  # 连接池超时 10 秒
                ),
                limits=httpx.Limits(
                    max_keepalive_connections=10,
                    max_connections=20,
                    keepalive_expiry=30.0,  # 连接保持时间 30 秒
                ),
            )
            # 测试连接
            try:
                response = await self._client.get("/health")
                response.raise_for_status()
                print(f"[SentenceRerankClient] 已连接到服务: {self.base_url}")
            except Exception as e:
                print(f"[SentenceRerankClient] 警告：无法连接到服务 {self.base_url}: {e}")
                print(f"[SentenceRerankClient] 请确保服务已启动")
    
    async def close(self):
        """关闭 HTTP 客户端连接"""
        if self._client is not None:
            await self._client.aclose()
            self._client = None
    
    @staticmethod
    def _sanitize_config(config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """
        清理配置字典，只保留可 JSON 序列化的字段
        
        移除不可序列化的对象（如 torch.device），只保留需要的配置参数。
        """
        if config is None:
            return None
        
        # 只保留句子重排序相关的配置参数
        allowed_keys = {
            "sentence_reserve_ratio",
            "sentence_rank_alpha",
            "sentence_rank_max_context_words",
        }
        
        sanitized = {}
        for key, value in config.items():
            if key in allowed_keys:
                # 确保值是基本类型（int, float, str, bool, None）
                if isinstance(value, (int, float, str, bool, type(None))):
                    sanitized[key] = value
                else:
                    # 尝试转换为字符串（作为后备方案）
                    try:
                        json.dumps(value)  # 测试是否可序列化
                        sanitized[key] = value
                    except (TypeError, ValueError):
                        # 如果无法序列化，尝试转换为字符串
                        sanitized[key] = str(value)
        
        return sanitized if sanitized else None
    
    async def filter_retrieval_results(
        self,
        question: str,
        retrieval_results: List[Dict[str, Any]],
        config: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        异步过滤检索结果
        
        :param question: 查询问题文本
        :param retrieval_results: 检索结果列表，每个元素包含 'id' 和 'contents' 字段
        :param config: 配置字典，可选参数：sentence_reserve_ratio, sentence_rank_alpha, sentence_rank_max_context_words
        :return: 过滤后的检索结果列表
        """
        if self._client is None:
            await self.connect()
        
        # 清理配置，只保留可序列化的字段
        sanitized_config = self._sanitize_config(config)
        
        # 构建请求体
        request_data = {
            "question": question,
            "retrieval_results": retrieval_results,
        }
        if sanitized_config is not None:
            request_data["config"] = sanitized_config
        
        # 重试逻辑
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                response = await self._client.post(
                    "/filter",
                    json=request_data,
                )
                response.raise_for_status()
                
                # 读取响应体
                result = response.json()
                filtered_results = result.get("filtered_results", [])
                
                return filtered_results
            
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 503:
                    # 服务未初始化，等待后重试
                    await asyncio.sleep(1.0 * (attempt + 1))
                    last_exception = e
                    continue
                else:
                    # 尝试获取服务器返回的详细错误信息
                    error_detail = None
                    try:
                        error_response = e.response.json()
                        error_detail = error_response.get("detail", None)
                    except Exception:
                        try:
                            error_detail = e.response.text[:500]  # 限制长度
                        except Exception:
                            error_detail = None
                    
                    # 构建更友好的错误消息
                    error_msg = f"句子重排序服务返回错误 (HTTP {e.response.status_code})"
                    if error_detail:
                        error_msg += f": {error_detail}"
                    else:
                        error_msg += f": {str(e)}"
                    
                    # 抛出包含详细信息的异常
                    raise RuntimeError(error_msg) from e
            except (httpx.RequestError, httpx.TimeoutException) as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                else:
                    raise
        
        # 所有重试都失败
        raise RuntimeError(f"请求失败，已重试 {self.max_retries} 次: {last_exception}")
    
    async def batch_filter_retrieval_results(
        self,
        requests: List[Dict[str, Any]],
    ) -> List[List[Dict[str, Any]]]:
        """
        批量过滤检索结果
        
        :param requests: 请求列表，每个元素为 {"question": ..., "retrieval_results": ..., "config": ...}
        :return: 过滤后的结果列表，与输入顺序对应
        """
        if self._client is None:
            await self.connect()
        
        # 构建批量请求体（清理配置）
        request_data = [
            {
                "question": req["question"],
                "retrieval_results": req["retrieval_results"],
                "config": self._sanitize_config(req.get("config")),
            }
            for req in requests
        ]
        
        # 重试逻辑
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                response = await self._client.post(
                    "/batch_filter",
                    json=request_data,
                )
                response.raise_for_status()
                
                result = response.json()
                return [item["filtered_results"] for item in result.get("results", [])]
            
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 503:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    last_exception = e
                    continue
                else:
                    raise
            except (httpx.RequestError, httpx.TimeoutException) as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                else:
                    raise
        
        raise RuntimeError(f"批量请求失败，已重试 {self.max_retries} 次: {last_exception}")
    
    async def health_check(self) -> Dict[str, Any]:
        """检查服务健康状态"""
        if self._client is None:
            await self.connect()
        
        try:
            response = await self._client.get("/health")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}


# ==================== 便捷函数 ====================

async def create_client(
    base_url: str = "http://localhost:8001",
    timeout: float = 300.0,
) -> SentenceRerankClient:
    """
    创建并连接客户端（便捷函数）
    
    :param base_url: 服务基础URL
    :param timeout: 请求超时时间（秒）
    :return: 已连接的客户端实例
    """
    client = SentenceRerankClient(base_url=base_url, timeout=timeout)
    await client.connect()
    return client


if __name__ == "__main__":
    """简单的客户端测试"""
    import asyncio
    
    async def test_client():
        async with SentenceRerankClient(base_url="http://localhost:8001") as client:
            # 健康检查
            health = await client.health_check()
            print(f"服务健康状态: {health}")
            
            # 测试过滤
            test_question = "What is machine learning?"
            test_results = [
                {
                    "id": "1",
                    "contents": "Machine Learning\nMachine learning is a subset of artificial intelligence."
                },
                {
                    "id": "2",
                    "contents": "Deep Learning\nDeep learning uses neural networks with multiple layers."
                },
            ]
            
            filtered = await client.filter_retrieval_results(
                question=test_question,
                retrieval_results=test_results,
                config={"sentence_reserve_ratio": 0.5},
            )
            
            print(f"\n过滤结果数量: {len(filtered)}")
            for i, result in enumerate(filtered[:3], 1):
                print(f"\n结果 {i}:")
                print(f"  Contents: {result.get('contents', '')[:100]}...")
                print(f"  Score: {result.get('sentence_avg_score', 'N/A')}")
    
    asyncio.run(test_client())

