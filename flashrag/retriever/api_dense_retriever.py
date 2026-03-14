import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import warnings
from typing import List
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import asyncio

from flashrag.retriever.base_retriever import BaseRetriever


class API_DenseRetriever(BaseRetriever):
    """
    通过HTTP API调用检索服务的Retriever类
    
    该类通过HTTP请求调用远程检索服务，接口与DenseRetriever完全一致，
    可以无缝替换DenseRetriever使用。
    
    配置示例:
    config = {
        "retrieval_method": "e5",
        "retrieval_topk": 10,
        "index_path": "",  # API模式下不需要
        "corpus_path": "",  # API模式下不需要
        "api_host": "127.0.0.1",  # API服务地址
        "api_port": 8000,  # API服务端口
        "api_timeout": 30,  # 请求超时时间（秒）
        "api_base_url": None,  # 如果提供，将直接使用此URL，忽略host和port
        # ... 其他BaseRetriever需要的配置
    }
    """
    
    def __init__(self, config: dict):
        """
        初始化API_DenseRetriever
        
        参数:
            config: 配置字典，必须包含:
                - api_host: API服务地址（如果api_base_url未提供）
                - api_port: API服务端口（如果api_base_url未提供）
                - api_timeout: 请求超时时间（可选，默认30秒）
                - api_base_url: 完整的API基础URL（可选，如果提供则忽略host和port）
                以及其他BaseRetriever需要的配置项
        """
        # 调用父类初始化（注意：API模式下index_path和corpus_path可能为空）
        # 为了兼容BaseRetriever，我们需要提供这些字段，即使不使用
        if "index_path" not in config:
            config["index_path"] = ""
        if "corpus_path" not in config:
            config["corpus_path"] = ""
        
        super().__init__(config)
        
        # 设置API相关配置
        if config.get("api_base_url"):
            # 如果提供了完整的base_url，直接使用
            self.api_base_url = config["api_base_url"].rstrip("/")
        else:
            # 否则从host和port构建
            api_host = config.get("api_host", "127.0.0.1")
            api_port = config.get("api_port", 8000)
            self.api_base_url = f"http://{api_host}:{api_port}"
        
        self.api_timeout = config.get("api_timeout", 30)
        self.retrieve_endpoint = f"{self.api_base_url}/retrieve"
        
        # 创建带重试机制的requests session
        self.session = requests.Session()
        retry_strategy = Retry(
            total=3,  # 总共重试3次
            backoff_factor=1,  # 重试间隔：1秒、2秒、4秒
            status_forcelist=[429, 500, 502, 503, 504],  # 这些状态码会触发重试
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # 测试连接
        try:
            self._test_connection()
        except Exception as e:
            # warnings.warn(f"无法连接到检索API服务 {self.api_base_url}: {e}")
            raise RuntimeError(f"无法连接到检索API服务,请确保检索服务已启动: {self.retrieve_endpoint}") from e
    
    def _test_connection(self):
        """
        测试API连接是否可用
        """
        try:
            response = self.session.get(
                f"{self.api_base_url}/docs",  # FastAPI的docs端点
                timeout=5
            )
            # 如果能够访问docs端点，说明服务可用
        except requests.exceptions.RequestException:
            # 如果docs端点不可用，尝试发送一个简单的检索请求
            test_payload = {
                "queries": ["test"],
                "topk": 1,
                "return_scores": False
            }
            response = self.session.post(
                self.retrieve_endpoint,
                json=test_payload,
                timeout=5
            )
            response.raise_for_status()
    
    def _search(self, query: str, num: int = None, return_score: bool = False):
        """
        单个查询检索
        
        参数:
            query: 查询文本
            num: 返回的文档数量，如果为None则使用self.topk
            return_score: 是否返回相似度分数
        
        返回:
            如果return_score=False: 返回文档列表
            如果return_score=True: 返回(document_list, score_list)元组
        """
        if num is None:
            num = self.topk
        
        # 构建请求payload
        payload = {
            "queries": [query],
            "topk": num,
            "return_scores": return_score
        }
        
        try:
            # 发送POST请求
            response = self.session.post(
                self.retrieve_endpoint,
                json=payload,
                timeout=self.api_timeout
            )
            response.raise_for_status()  # 如果状态码不是200，会抛出异常
            
            # 解析响应
            result = response.json()
            
            # 提取第一个查询的结果（因为我们只发送了一个查询）
            if "result" not in result or len(result["result"]) == 0:
                if return_score:
                    return [], []
                else:
                    return []
            
            query_result = result["result"][0]
            
            # 确保 query_result 是列表类型（健壮性检查）
            if not isinstance(query_result, list):
                query_result = []
            
            # 解析结果格式
            if return_score:
                # 如果返回了分数，格式为 [{"document": {...}, "score": ...}, ...]
                documents = []
                scores = []
                for item in query_result:
                    if isinstance(item, dict) and "document" in item:
                        documents.append(item["document"])
                        scores.append(item.get("score", 0.0))
                    else:
                        # 兼容格式：如果没有document字段，直接使用item
                        documents.append(item)
                        scores.append(item.get("score", 0.0) if isinstance(item, dict) else 0.0)
                return documents, scores
            else:
                # 如果没有返回分数，直接返回文档列表
                return query_result
                
        except requests.exceptions.Timeout:
            warnings.warn(f"检索请求超时（超过{self.api_timeout}秒）")
            if return_score:
                return [], []
            else:
                return []
        except requests.exceptions.ConnectionError as e:
            warnings.warn(f"无法连接到检索API服务: {self.retrieve_endpoint}")
            warnings.warn("检索服务不可用，抛出异常")
            raise RuntimeError(f"无法连接到检索API服务: {self.retrieve_endpoint}") from e
        except requests.exceptions.HTTPError as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_msg += f", 响应内容: {e.response.text}"
                except:
                    pass
            warnings.warn(f"检索API返回错误: {error_msg}")
            warnings.warn("检索服务返回错误，抛出异常")
            raise RuntimeError(f"检索API返回错误: {error_msg}") from e
        except Exception as e:
            warnings.warn(f"检索过程中发生错误: {type(e).__name__}: {e}")
            warnings.warn("检索服务异常，抛出异常")
            raise

    async def asearch(self, query: str, num: int = None, return_score: bool = False):
        """
        异步单个查询检索接口。

        默认在事件循环的线程池中调用同步的 `_search`，从而与其他
        async 任务并发执行网络 I/O。
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._search, query, num, return_score
        )

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        """
        批量查询检索
        
        参数:
            query_list: 查询文本列表
            num: 每个查询返回的文档数量，如果为None则使用self.topk
            return_score: 是否返回相似度分数
        
        返回:
            如果return_score=False: 返回结果列表，每个元素是一个查询的文档列表
            如果return_score=True: 返回(results, scores)元组，都是列表的列表
        """
        if isinstance(query_list, str):
            query_list = [query_list]
        
        if num is None:
            num = self.topk
        
        # 构建请求payload
        payload = {
            "queries": query_list,
            "topk": num,
            "return_scores": return_score
        }
        
        try:
            # 发送POST请求
            response = self.session.post(
                self.retrieve_endpoint,
                json=payload,
                timeout=self.api_timeout
            )
            response.raise_for_status()
            
            # 解析响应
            result = response.json()
            
            if "result" not in result:
                # 如果没有result字段，返回空结果
                if return_score:
                    return [[] for _ in query_list], [[] for _ in query_list]
                else:
                    return [[] for _ in query_list]
            
            api_results = result["result"]
            
            # 确保结果数量与查询数量一致
            if len(api_results) != len(query_list):
                warnings.warn(
                    f"API返回的结果数量({len(api_results)})与查询数量({len(query_list)})不一致"
                )
            
            # 解析每个查询的结果
            results = []
            scores = []
            
            for query_result in api_results:
                # 确保 query_result 是列表类型（健壮性检查）
                if not isinstance(query_result, list):
                    query_result = []
                
                if return_score:
                    # 如果返回了分数，格式为 [{"document": {...}, "score": ...}, ...]
                    documents = []
                    query_scores = []
                    for item in query_result:
                        if isinstance(item, dict) and "document" in item:
                            documents.append(item["document"])
                            query_scores.append(item.get("score", 0.0))
                        else:
                            # 兼容格式
                            documents.append(item)
                            query_scores.append(
                                item.get("score", 0.0) if isinstance(item, dict) else 0.0
                            )
                    results.append(documents)
                    scores.append(query_scores)
                else:
                    # 如果没有返回分数，直接使用结果
                    results.append(query_result)
            
            if return_score:
                return results, scores
            else:
                return results
                
        except requests.exceptions.Timeout:
            warnings.warn(f"批量检索请求超时（超过{self.api_timeout}秒）")
            if return_score:
                return [[] for _ in query_list], [[] for _ in query_list]
            else:
                return [[] for _ in query_list]
        except requests.exceptions.ConnectionError as e:
            warnings.warn(f"无法连接到检索API服务: {self.retrieve_endpoint}")
            warnings.warn("检索服务不可用，抛出异常")
            raise RuntimeError(f"无法连接到检索API服务: {self.retrieve_endpoint}") from e
        except requests.exceptions.HTTPError as e:
            error_msg = str(e)
            if hasattr(e, 'response') and e.response is not None:
                try:
                    error_msg += f", 响应内容: {e.response.text}"
                except:
                    pass
            warnings.warn(f"检索API返回错误: {error_msg}")
            warnings.warn("检索服务返回错误，抛出异常")
            raise RuntimeError(f"检索API返回错误: {error_msg}") from e
        except Exception as e:
            warnings.warn(f"批量检索过程中发生错误: {type(e).__name__}: {e}")
            warnings.warn("检索服务异常，抛出异常")
            raise

    async def abatch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        """
        异步批量检索接口。

        同样使用线程池调度同步 `_batch_search`，接口形式与 `_batch_search`
        保持一致，方便在 async pipeline 中直接 await。
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._batch_search, query_list, num, return_score
        )

    def __del__(self):
        """
        清理资源，关闭session
        """
        if hasattr(self, 'session'):
            self.session.close()
            
            
if __name__ == "__main__":
    config = {
        "api_host": "10.1.20.200",
        "api_port": 5510,
        "api_timeout": 360,
        "api_base_url": None,
    }
    retriever = API_DenseRetriever(config)
    results = retriever.search("What is the capital of France?", num=10, return_score=True)
    print(results)