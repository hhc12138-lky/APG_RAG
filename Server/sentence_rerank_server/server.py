"""
句子重排序服务 - FastAPI 异步高并发服务（优化版本）

基于 SentenceRerankTool 提供异步并发的句子过滤服务。
支持本地和在线部署，可以处理大量并发请求。

优化特性：
1. 批处理队列：收集多个请求并批量处理，利用 sentence_rank_plus_batch 提升性能
2. GPU ID 支持：可指定使用的 GPU 设备（如 cuda:0, cuda:1）
3. 异步队列处理：使用时间窗口和批次大小双重触发机制

启动示例：
python server.py --host 0.0.0.0 --port 8003 --gpu-id 3
"""

import sys
import os



# 添加项目根目录到路径
sys.path.append("/root/mount/ReasoningRAG/APG_RAG")

# 在导入 torch 之前解析 GPU ID 参数并设置 CUDA_VISIBLE_DEVICES
# 这样确保 CUDA_VISIBLE_DEVICES 在 PyTorch 初始化前生效
# 检查 sys.argv 中是否有 --gpu-id 参数
if '--gpu-id' in sys.argv:
    try:
        gpu_id_index = sys.argv.index('--gpu-id')
        if gpu_id_index + 1 < len(sys.argv):
            gpu_id = sys.argv[gpu_id_index + 1]
            os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
            print(f"[预初始化] 设置 CUDA_VISIBLE_DEVICES={gpu_id} (物理GPU ID)，将在导入 torch 前生效")
    except (ValueError, IndexError):
        pass  # 如果参数格式不正确，忽略

import asyncio
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager
from dataclasses import dataclass
import uuid
import traceback

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import torch
import numpy as np

from apg_ppl.src.module.sentence_rerank_module import SentenceRerankTool
from apg_ppl.src.module.sentence_rerank_module_new import SentenceRerankTool_v2


# python server.py --host 0.0.0.0 --port 8003 --gpu-id 2
# 全局切换开关：默认使用新版 v2（正交补全 + 语义保真度）
SENTENCE_RERANK_TOOL_VERSION = "v2"  # 可选： "v1" | "v2"

# ==================== 请求和响应模型 ====================

class FilterRequest(BaseModel):
    """句子过滤请求模型"""
    question: str = Field(..., description="查询问题文本")
    retrieval_results: List[Dict[str, Any]] = Field(..., description="检索结果列表，每个元素包含 'id' 和 'contents' 字段")
    config: Optional[Dict[str, Any]] = Field(
        default=None,
        description="配置字典，可选参数：sentence_reserve_ratio, sentence_rank_rho, sentence_rank_max_context_words（旧版可用 sentence_rank_alpha）"
    )


class FilterResponse(BaseModel):
    """句子过滤响应模型"""
    filtered_results: List[Dict[str, Any]] = Field(..., description="过滤后的检索结果列表")
    status: str = Field(default="success", description="处理状态")


# ==================== 批处理队列管理 ====================

@dataclass
class BatchRequest:
    """批处理请求项"""
    question: str
    retrieval_results: List[Dict[str, Any]]
    config: Dict[str, Any]
    future: asyncio.Future
    request_id: str


class BatchProcessor:
    """批处理队列处理器
    
    收集多个请求，当达到批次大小或时间窗口时，触发批量处理。
    使用 sentence_rank_plus_batch 进行高效的批量推理。
    """
    
    def __init__(
        self,
        tool: SentenceRerankTool,
        batch_size: int = 4,
        batch_timeout: float = 0.1,  # 100ms 时间窗口
        max_workers: int = 4,
    ):
        """
        :param tool: SentenceRerankTool 实例
        :param batch_size: 触发批处理的批次大小
        :param batch_timeout: 批处理时间窗口（秒）
        :param max_workers: 批处理内部的并行线程数
        """
        self.tool = tool
        self.batch_size = batch_size
        self.batch_timeout = batch_timeout
        self.max_workers = max_workers
        
        self.queue: asyncio.Queue = asyncio.Queue()
        self._processor_task: Optional[asyncio.Task] = None
        self._running = False
    
    async def start(self):
        """启动批处理处理器"""
        self._running = True
        self._processor_task = asyncio.create_task(self._process_loop())
    
    async def stop(self):
        """停止批处理处理器"""
        self._running = False
        if self._processor_task:
            await self._processor_task
    
    async def submit(
        self,
        question: str,
        retrieval_results: List[Dict[str, Any]],
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """提交一个请求到批处理队列
        
        :return: 过滤后的检索结果
        """
        future = asyncio.Future()
        request_id = str(uuid.uuid4())
        
        batch_request = BatchRequest(
            question=question,
            retrieval_results=retrieval_results,
            config=config,
            future=future,
            request_id=request_id,
        )
        
        await self.queue.put(batch_request)
        return await future
    
    async def _process_loop(self):
        """批处理循环"""
        while self._running:
            try:
                # 收集一批请求
                batch = await self._collect_batch()
                if batch:
                    # 处理这批请求
                    await self._process_batch(batch)
                else:
                    # 如果没有收集到请求，稍作延迟避免CPU空转
                    await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[BatchProcessor] 批处理错误: {e}")
                traceback.print_exc()
                # 对于错误的批次，设置所有 future 为异常
                if 'batch' in locals() and batch:
                    for req in batch:
                        if not req.future.done():
                            req.future.set_exception(e)
    
    async def _collect_batch(self) -> List[BatchRequest]:
        """收集一批请求（基于时间窗口和批次大小）"""
        batch: List[BatchRequest] = []
        timeout = self.batch_timeout
        
        # 等待第一个请求
        try:
            first_request = await asyncio.wait_for(self.queue.get(), timeout=timeout)
            batch.append(first_request)
        except asyncio.TimeoutError:
            return []
        
        # 收集更多请求直到达到批次大小或超时
        start_time = asyncio.get_event_loop().time()
        while len(batch) < self.batch_size:
            remaining_time = timeout - (asyncio.get_event_loop().time() - start_time)
            if remaining_time <= 0:
                break
            
            try:
                request = await asyncio.wait_for(self.queue.get(), timeout=remaining_time)
                batch.append(request)
            except asyncio.TimeoutError:
                break
        
        return batch
    
    async def _process_batch(self, batch: List[BatchRequest]):
        """处理一批请求"""
        if not batch:
            return
        
        # 准备批量输入
        questions = [req.question for req in batch]
        batch_retrieval_results = [req.retrieval_results for req in batch]
        
        # 合并配置（使用第一个请求的配置，或合并所有配置的默认值）
        default_config = {
            "sentence_reserve_ratio": 0.7,
            # "sentence_rank_alpha": 0.8,  # 旧版线性加权
            "sentence_rank_rho": 0.98,     # 新版语义保真度阈值
            "sentence_rank_max_context_words": 100,
        }
        if batch[0].config:
            default_config.update(batch[0].config)
        
        sentence_reserve_ratio = default_config.get("sentence_reserve_ratio", 0.7)
        fidelity_rho = default_config.get("sentence_rank_rho", 0.98)
        alpha = default_config.get("sentence_rank_alpha", 0.8)  # 兼容旧版开关
        max_context_words = default_config.get("sentence_rank_max_context_words", 100)
        
        # 在线程池中执行批量推理（避免阻塞事件循环）
        loop = asyncio.get_event_loop()
        batch_results = await loop.run_in_executor(
            None,
            self._batch_inference_sync,
            questions,
            batch_retrieval_results,
            sentence_reserve_ratio,
            fidelity_rho,
            alpha,
            max_context_words,
        )
        
        # 设置所有 future 的结果
        for req, result in zip(batch, batch_results):
            if not req.future.done():
                req.future.set_result(result)
    
    def _batch_inference_sync(
        self,
        questions: List[str],
        batch_retrieval_results: List[List[Dict[str, Any]]],
        sentence_reserve_ratio: float,
        fidelity_rho: float,
        alpha: float,
        max_context_words: int,
    ) -> List[List[Dict[str, Any]]]:
        """同步批量推理（在线程池中执行）"""
        # 1. 批量编码所有查询
        query_embs_np = self.tool.encoder.encode(questions)
        if isinstance(query_embs_np, list):
            query_embs_np = np.array(query_embs_np)
        else:
            query_embs_np = np.array(query_embs_np)
        
        # 2. 转换为 torch tensor 并归一化
        query_batch_emb = torch.from_numpy(query_embs_np).to(self.tool.device)
        norms = query_batch_emb.norm(dim=-1, keepdim=True)
        query_batch_emb = query_batch_emb / torch.where(norms > 0, norms, torch.ones_like(norms))
        
        # 3. 调用批处理方法
        # ===== 新版：正交补全 + 语义保真度约束 =====
        batch_results = self.tool.sentence_rank_plus_batch(
            query_batch_emb=query_batch_emb,
            batch_retrieval_results=batch_retrieval_results,
            sentence_reserve_ratio=sentence_reserve_ratio,
            rho=fidelity_rho,
            max_context_words=max_context_words,
            max_workers=self.max_workers,
            show_progress=False,
        )
        # # ===== 旧版：线性 alpha 加权（需要时取消注释启用） =====
        # batch_results = self.tool.sentence_rank_plus_batch(
        #     query_batch_emb=query_batch_emb,
        #     batch_retrieval_results=batch_retrieval_results,
        #     sentence_reserve_ratio=sentence_reserve_ratio,
        #     alpha=alpha,
        #     max_context_words=max_context_words,
        #     max_workers=self.max_workers,
        #     show_progress=False,
        # )
        
        # 4. 格式化输出（确保包含 id 字段）
        formatted_results = []
        for idx, result in enumerate(batch_results):
            formatted_result = []
            for doc_idx, doc in enumerate(result, start=1):
                if not isinstance(doc, dict):
                    formatted_result.append({"id": doc_idx, "contents": str(doc)})
                else:
                    new_doc = dict(doc)
                    if "id" not in new_doc:
                        new_doc["id"] = doc_idx
                    formatted_result.append(new_doc)
            formatted_results.append(formatted_result)
        
        return formatted_results


# ==================== 全局服务实例 ====================

class SentenceRerankService:
    """句子重排序服务单例（优化版本，支持批处理）"""
    
    _instance: Optional['SentenceRerankService'] = None
    _tool: Optional[SentenceRerankTool] = None
    _batch_processor: Optional[BatchProcessor] = None
    _lock = asyncio.Lock()
    _use_batch: bool = True  # 是否使用批处理模式
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def initialize(
        self,
        config: Dict[str, Any],
        device: str = "cpu",
        use_batch: bool = True,
        batch_size: int = 8,
        batch_timeout: float = 0.1,
        max_workers: int = 4,
    ):
        """
        初始化服务（线程安全）
        
        :param config: 模型配置
        :param device: 计算设备，如 "cpu", "cuda:0"。注意：如果设置了 CUDA_VISIBLE_DEVICES，应使用 "cuda:0"（逻辑GPU）
        :param use_batch: 是否使用批处理模式
        :param batch_size: 批处理批次大小
        :param batch_timeout: 批处理时间窗口（秒）
        :param max_workers: 批处理内部的并行线程数
        """
        if self._tool is None:
            if SENTENCE_RERANK_TOOL_VERSION.lower() == "v1":
                self._tool = SentenceRerankTool(config=config, device=device)
                print(f"[SentenceRerankService] 使用 SentenceRerankTool v1，设备: {device}")
            elif SENTENCE_RERANK_TOOL_VERSION.lower() == "v2":
                self._tool = SentenceRerankTool_v2(config=config, device=device)
                print(f"[SentenceRerankService] 使用 SentenceRerankTool_v2（新版），设备: {device}")
            else:
                raise ValueError(f"未知的 SENTENCE_RERANK_TOOL_VERSION: {SENTENCE_RERANK_TOOL_VERSION}")
        
        self._use_batch = use_batch
        if use_batch and self._batch_processor is None:
            self._batch_processor = BatchProcessor(
                tool=self._tool,
                batch_size=batch_size,
                batch_timeout=batch_timeout,
                max_workers=max_workers,
            )
            print(f"[SentenceRerankService] 批处理模式已启用 (batch_size={batch_size}, timeout={batch_timeout}s)")
        
        return self._tool
    
    async def start_batch_processor(self):
        """启动批处理处理器（需要在事件循环中调用）"""
        if self._batch_processor and self._use_batch:
            await self._batch_processor.start()
    
    async def stop_batch_processor(self):
        """停止批处理处理器"""
        if self._batch_processor:
            await self._batch_processor.stop()
    
    @property
    def tool(self) -> SentenceRerankTool:
        """获取工具实例"""
        if self._tool is None:
            raise RuntimeError("服务未初始化，请先调用 initialize()")
        return self._tool
    
    async def filter_async(
        self,
        question: str,
        retrieval_results: List[Dict[str, Any]],
        config: Optional[Dict[str, Any]] = None,
        use_batch: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        异步过滤检索结果
        
        如果启用批处理模式，会将请求加入批处理队列，利用 sentence_rank_plus_batch 提升性能。
        否则使用传统的单请求处理方式。
        
        :param use_batch: 是否使用批处理（None 时使用服务默认设置）
        """
        if not retrieval_results:
            return []
        
        # 使用默认配置或合并用户配置
        default_config = {
            "sentence_reserve_ratio": 0.7,
            # "sentence_rank_alpha": 0.8,  # 旧版线性加权
            "sentence_rank_rho": 0.98,     # 新版语义保真度
            "sentence_rank_max_context_words": 100,
        }
        if config:
            default_config.update(config)
        
        # 决定是否使用批处理
        should_use_batch = use_batch if use_batch is not None else self._use_batch
        
        if should_use_batch and self._batch_processor:
            # 使用批处理模式
            return await self._batch_processor.submit(
                question=question,
                retrieval_results=retrieval_results,
                config=default_config,
            )
        else:
            # 使用传统单请求处理模式
            loop = asyncio.get_event_loop()
            filtered_results = await loop.run_in_executor(
                None,  # 使用默认线程池
                self._filter_sync,
                question,
                retrieval_results,
                default_config,
            )
            return filtered_results
    
    def _filter_sync(
        self,
        question: str,
        retrieval_results: List[Dict[str, Any]],
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """同步过滤方法（在线程池中执行）"""
        return self.tool.filter_retrieval_results(
            question=question,
            retrieval_results=retrieval_results,
            config=config,
        )


# 全局服务实例
service = SentenceRerankService()


# ==================== FastAPI 应用生命周期 ====================

# 全局变量存储启动参数（在main函数中设置）
_startup_config = {
    "device": None,
    "use_batch": True,
    "batch_size": 8,
    "batch_timeout": 0.1,
    "max_workers": 4,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时初始化
    print("[SentenceRerankService] 正在初始化服务...")
    
    # 从环境变量或全局配置获取设备
    device = _startup_config["device"]
    if device is None:
        device = os.getenv("SENTENCE_RERANK_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    
    # 检查是否设置了 CUDA_VISIBLE_DEVICES
    # 如果设置了 CUDA_VISIBLE_DEVICES，PyTorch 会将指定的 GPU 映射为逻辑 GPU 0
    # 所以应该使用 cuda:0（这是逻辑GPU，不是物理GPU）
    cuda_visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if cuda_visible:
        if torch.cuda.is_available():
            device = "cuda:0"
            print(f"[SentenceRerankService] 检测到 CUDA_VISIBLE_DEVICES={cuda_visible}，将使用逻辑 GPU 0")
        else:
            device = "cpu"
            print(f"[警告] CUDA_VISIBLE_DEVICES={cuda_visible} 但 CUDA 不可用，将使用 CPU")
    else:
        # 如果没有设置 CUDA_VISIBLE_DEVICES，根据 device 配置处理
        if device == "cuda" and torch.cuda.is_available():
            device = "cuda:0"
        elif device.startswith("cuda:") and torch.cuda.is_available():
            # 验证 GPU ID 是否有效
            gpu_id_str = device.split(":")[1]
            try:
                gpu_id = int(gpu_id_str)
                if gpu_id >= torch.cuda.device_count():
                    print(f"[警告] GPU {gpu_id} 不存在，可用GPU数量: {torch.cuda.device_count()}，将使用 cuda:0")
                    device = "cuda:0"
                else:
                    print(f"[SentenceRerankService] 将使用 GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}")
            except ValueError:
                print(f"[警告] 无效的 GPU ID: {gpu_id_str}，将使用 cuda:0")
                device = "cuda:0"
        elif not torch.cuda.is_available():
            device = "cpu"
            print(f"[警告] CUDA 不可用，将使用 CPU")
    
    # 默认配置（可以从环境变量或配置文件读取）
    default_config = {
        "retrieval_method": "e5",
        "retrieval_model_path": os.getenv("RETRIEVAL_MODEL_PATH", "/root/mount/Models/e5-base-v2"),
        "retrieval_query_max_length": int(os.getenv("RETRIEVAL_QUERY_MAX_LENGTH", "512")),
        "retrieval_use_fp16": os.getenv("RETRIEVAL_USE_FP16", "True").lower() == "true",
        "retrieval_pooling_method": os.getenv("RETRIEVAL_POOLING_METHOD", "mean"),
        "instruction": os.getenv("RETRIEVAL_INSTRUCTION", "query: "),
    }
    
    # 初始化服务（包括批处理处理器）
    # 注意：如果设置了 CUDA_VISIBLE_DEVICES，device 应该是 "cuda:0"（逻辑GPU）
    service.initialize(
        config=default_config,
        device=device,
        use_batch=_startup_config["use_batch"],
        batch_size=_startup_config["batch_size"],
        batch_timeout=_startup_config["batch_timeout"],
        max_workers=_startup_config["max_workers"],
    )
    
    # 启动批处理处理器
    if _startup_config["use_batch"]:
        await service.start_batch_processor()
    
    print("[SentenceRerankService] 服务初始化完成")
    
    yield
    
    # 关闭时清理
    print("[SentenceRerankService] 服务正在关闭...")
    
    # 停止批处理处理器
    if _startup_config["use_batch"]:
        await service.stop_batch_processor()
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[SentenceRerankService] 服务已关闭")


# ==================== FastAPI 应用 ====================

app = FastAPI(
    title="句子重排序服务",
    description="基于 SentenceRerankTool 的异步高并发句子过滤服务",
    version="1.0.0",
    lifespan=lifespan,
)

# 添加 CORS 中间件（允许跨域请求）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制具体域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== API 端点 ====================

@app.get("/")
async def root():
    """根路径，返回服务信息"""
    return {
        "service": "句子重排序服务",
        "version": "1.0.0",
        "status": "running",
        "device": service.tool.device if service._tool else "未初始化",
    }


@app.get("/health")
async def health_check():
    """健康检查端点"""
    if service._tool is None:
        raise HTTPException(status_code=503, detail="服务未初始化")
    return {
        "status": "healthy",
        "device": service.tool.device,
    }


@app.post("/filter", response_model=FilterResponse)
async def filter_retrieval_results(request: FilterRequest):
    """
    过滤检索结果的主端点
    
    接收查询问题和检索结果，返回过滤后的句子级别结果。
    支持异步并发处理多个请求。
    """
    try:
        filtered_results = await service.filter_async(
            question=request.question,
            retrieval_results=request.retrieval_results,
            config=request.config,
        )
        
        return FilterResponse(
            filtered_results=filtered_results,
            status="success",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"处理请求时发生错误: {str(e)}"
        )


@app.post("/batch_filter")
async def batch_filter_retrieval_results(requests: List[FilterRequest]):
    """
    批量过滤检索结果端点（优化版本）
    
    接收多个请求，使用批处理 API 统一处理，提升性能。
    适用于需要同时处理多个查询的场景。
    
    注意：此端点会直接调用 sentence_rank_plus_batch，比单个请求处理更高效。
    """
    try:
        if not requests:
            return {
                "results": [],
                "total": 0,
            }
        
        # 如果只有一个请求，使用单请求处理
        if len(requests) == 1:
            result = await service.filter_async(
                question=requests[0].question,
                retrieval_results=requests[0].retrieval_results,
                config=requests[0].config,
                use_batch=True,  # 仍然使用批处理队列
            )
            return {
                "results": [{"filtered_results": result, "status": "success"}],
                "total": 1,
            }
        
        # 多个请求时，可以直接使用批处理队列，或者直接调用批处理API
        # 为了最大化性能，这里直接使用批处理队列（会自动收集并批量处理）
        tasks = [
            service.filter_async(
                question=req.question,
                retrieval_results=req.retrieval_results,
                config=req.config,
                use_batch=True,  # 强制使用批处理模式
            )
            for req in requests
        ]
        
        results = await asyncio.gather(*tasks)
        
        return {
            "results": [
                {"filtered_results": result, "status": "success"}
                for result in results
            ],
            "total": len(results),
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"批量处理请求时发生错误: {str(e)}"
        )


# ==================== 主函数 ====================

def main():
    """启动服务（优化版本，支持 GPU ID 和批处理配置）"""
    import argparse
    
    parser = argparse.ArgumentParser(description="启动句子重排序服务（优化版本）")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="服务主机地址")
    parser.add_argument("--port", type=int, default=8001, help="服务端口")
    parser.add_argument("--workers", type=int, default=1, help="工作进程数（建议为1，因为模型加载在内存中）")
    parser.add_argument("--reload", action="store_true", help="开发模式：自动重载")
    
    # GPU 相关参数
    parser.add_argument("--gpu-id", type=int, default=None, help="指定使用的 GPU ID（如 0, 1, 2...）。如果不指定，使用默认设备")
    parser.add_argument("--device", type=str, default=None, help="指定设备（如 'cpu', 'cuda', 'cuda:0'）。如果指定了 --gpu-id，此参数会被忽略")
    
    # 批处理相关参数
    parser.add_argument("--no-batch", action="store_true", help="禁用批处理模式（使用传统的单请求处理）")
    parser.add_argument("--batch-size", type=int, default=8, help="批处理批次大小（默认: 8）")
    parser.add_argument("--batch-timeout", type=float, default=0.1, help="批处理时间窗口，单位秒（默认: 0.1）")
    parser.add_argument("--max-workers", type=int, default=4, help="批处理内部的并行线程数（默认: 4）")
    
    args = parser.parse_args()
    
    # 确定设备
    if args.gpu_id is not None:
        # CUDA_VISIBLE_DEVICES 已经在文件开头设置（在导入 torch 之前）
        # 所以 PyTorch 只能看到指定的 GPU，映射为逻辑 GPU 0
        device = "cuda:0"  # 使用逻辑 GPU 0，因为 CUDA_VISIBLE_DEVICES 已经设置了
        print(f"[SentenceRerankService] 将使用逻辑 GPU 0 (映射到物理 GPU {args.gpu_id})")
    elif args.device:
        device = args.device
        print(f"[SentenceRerankService] 使用指定的设备: {device}")
    else:
        device = None  # 将在 lifespan 中根据环境变量决定
        print(f"[SentenceRerankService] 使用默认设备（从环境变量或自动检测）")
    
    # 设置全局启动配置
    global _startup_config
    _startup_config = {
        "device": device,
        "use_batch": not args.no_batch,
        "batch_size": args.batch_size,
        "batch_timeout": args.batch_timeout,
        "max_workers": args.max_workers,
    }
    
    print(f"[SentenceRerankService] 启动服务: http://{args.host}:{args.port}")
    print(f"[SentenceRerankService] 工作进程数: {args.workers}")
    print(f"[SentenceRerankService] 批处理模式: {'启用' if _startup_config['use_batch'] else '禁用'}")
    if _startup_config['use_batch']:
        print(f"[SentenceRerankService] 批处理配置: batch_size={args.batch_size}, timeout={args.batch_timeout}s, max_workers={args.max_workers}")
    
    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()

