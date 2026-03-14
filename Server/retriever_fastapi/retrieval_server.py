import json
import os
import warnings
from typing import List, Dict, Optional
import argparse
import asyncio
from collections import deque
from datetime import datetime

import faiss
import torch
import numpy as np
from transformers import AutoConfig, AutoTokenizer, AutoModel
from tqdm import tqdm
import datasets

import uvicorn
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel

def load_corpus(corpus_path: str):
    corpus = datasets.load_dataset(
        'json', 
        data_files=corpus_path,
        split="train",
        num_proc=4
    )
    return corpus

def read_jsonl(file_path):
    data = []
    with open(file_path, "r") as f:
        for line in f:
            data.append(json.loads(line))
    return data

def load_docs(corpus, doc_idxs):
    results = [corpus[int(idx)] for idx in doc_idxs]
    return results

def load_model(model_path: str, use_fp16: bool = False, gpu_id: int = 0):
    """加载模型到指定GPU
    
    注意：如果设置了CUDA_VISIBLE_DEVICES环境变量，gpu_id应该设为0
    因为CUDA_VISIBLE_DEVICES会重新映射设备ID
    """
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    
    # 设置使用特定的GPU
    # 如果CUDA_VISIBLE_DEVICES已设置，使用逻辑设备ID 0
    device = torch.device(f"cuda:{gpu_id}")
    model.to(device)
    
    if use_fp16: 
        model = model.half()
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
    return model, tokenizer, device

def pooling(
    pooler_output,
    last_hidden_state,
    attention_mask = None,
    pooling_method = "mean"
):
    if pooling_method == "mean":
        last_hidden = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
        return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
    elif pooling_method == "cls":
        return last_hidden_state[:, 0]
    elif pooling_method == "pooler":
        return pooler_output
    else:
        raise NotImplementedError("Pooling method not implemented!")

class Encoder:
    def __init__(self, model_name, model_path, pooling_method, max_length, use_fp16, gpu_id=0):
        self.model_name = model_name
        self.model_path = model_path
        self.pooling_method = pooling_method
        self.max_length = max_length
        self.use_fp16 = use_fp16
        self.gpu_id = gpu_id

        self.model, self.tokenizer, self.device = load_model(
            model_path=model_path, 
            use_fp16=use_fp16,
            gpu_id=gpu_id
        )
        self.model.eval()

    @torch.no_grad()
    def encode(self, query_list: List[str], is_query=True) -> np.ndarray:
        # processing query for different encoders
        if isinstance(query_list, str):
            query_list = [query_list]

        if "e5" in self.model_name.lower():
            if is_query:
                query_list = [f"query: {query}" for query in query_list]
            else:
                query_list = [f"passage: {query}" for query in query_list]

        if "bge" in self.model_name.lower():
            if is_query:
                query_list = [f"Represent this sentence for searching relevant passages: {query}" for query in query_list]

        inputs = self.tokenizer(query_list,
                                max_length=self.max_length,
                                padding=True,
                                truncation=True,
                                return_tensors="pt"
                                )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        if "T5" in type(self.model).__name__:
            # T5-based retrieval model
            decoder_input_ids = torch.zeros(
                (inputs['input_ids'].shape[0], 1), dtype=torch.long
            ).to(inputs['input_ids'].device)
            output = self.model(
                **inputs, decoder_input_ids=decoder_input_ids, return_dict=True
            )
            query_emb = output.last_hidden_state[:, 0, :]
        else:
            output = self.model(**inputs, return_dict=True)
            query_emb = pooling(output.pooler_output,
                                output.last_hidden_state,
                                inputs['attention_mask'],
                                self.pooling_method)
            if "dpr" not in self.model_name.lower():
                query_emb = torch.nn.functional.normalize(query_emb, dim=-1)

        query_emb = query_emb.detach().cpu().numpy()
        query_emb = query_emb.astype(np.float32, order="C")
        
        del inputs, output
        torch.cuda.empty_cache()

        return query_emb

class BaseRetriever:
    def __init__(self, config):
        self.config = config
        self.retrieval_method = config.retrieval_method
        self.topk = config.retrieval_topk
        
        self.index_path = config.index_path
        self.corpus_path = config.corpus_path

    def _search(self, query: str, num: int, return_score: bool):
        raise NotImplementedError

    def _batch_search(self, query_list: List[str], num: int, return_score: bool):
        raise NotImplementedError

    def search(self, query: str, num: int = None, return_score: bool = False):
        return self._search(query, num, return_score)
    
    def batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        return self._batch_search(query_list, num, return_score)



# class BM25Retriever(BaseRetriever):
#     def __init__(self, config):
#         super().__init__(config)
#         from pyserini.search.lucene import LuceneSearcher
#         self.searcher = LuceneSearcher(self.index_path)
#         self.contain_doc = self._check_contain_doc()
#         if not self.contain_doc:
#             self.corpus = load_corpus(self.corpus_path)
#         self.max_process_num = 8
    
#     def _check_contain_doc(self):
#         return self.searcher.doc(0).raw() is not None

#     def _search(self, query: str, num: int = None, return_score: bool = False):
#         if num is None:
#             num = self.topk
#         hits = self.searcher.search(query, num)
#         if len(hits) < 1:
#             if return_score:
#                 return [], []
#             else:
#                 return []
#         scores = [hit.score for hit in hits]
#         if len(hits) < num:
#             warnings.warn('Not enough documents retrieved!')
#         else:
#             hits = hits[:num]

#         if self.contain_doc:
#             all_contents = [
#                 json.loads(self.searcher.doc(hit.docid).raw())['contents'] 
#                 for hit in hits
#             ]
#             results = [
#                 {
#                     'title': content.split("\n")[0].strip("\""),
#                     'text': "\n".join(content.split("\n")[1:]),
#                     'contents': content
#                 } 
#                 for content in all_contents
#             ]
#         else:
#             results = load_docs(self.corpus, [hit.docid for hit in hits])

#         if return_score:
#             return results, scores
#         else:
#             return results

#     def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
#         results = []
#         scores = []
#         for query in query_list:
#             item_result, item_score = self._search(query, num, True)
#             results.append(item_result)
#             scores.append(item_score)
#         if return_score:
#             return results, scores
#         else:
#             return results



class DenseRetriever(BaseRetriever):
    def __init__(self, config):
        super().__init__(config)
        print(f"正在加载index {self.index_path}中......")
        self.index = faiss.read_index(self.index_path)
        print(f"faiss加载完成")
        
        # 如果使用GPU，将faiss index移到指定GPU
        if config.faiss_gpu:
            gpu_id = getattr(config, 'gpu_id', 0)
            print(f"正在将faiss index移到GPU {gpu_id}...")
            
            # 使用单GPU资源
            res = faiss.StandardGpuResources()
            
            # 配置GPU选项
            co = faiss.GpuClonerOptions()
            co.useFloat16 = True
            
            # 将index移到指定GPU
            self.index = faiss.index_cpu_to_gpu(res, gpu_id, self.index, co)
            print(f"faiss index已移到GPU {gpu_id}")

        print(f"正在加载corpus {self.corpus_path}中......")
        self.corpus = load_corpus(self.corpus_path)
        print(f"corpus 加载完成")
        
        self.encoder = Encoder(
            model_name = self.retrieval_method,
            model_path = config.retrieval_model_path,
            pooling_method = config.retrieval_pooling_method,
            max_length = config.retrieval_query_max_length,
            use_fp16 = config.retrieval_use_fp16,
            gpu_id = getattr(config, 'gpu_id', 0)
        )
        self.topk = config.retrieval_topk
        self.batch_size = config.retrieval_batch_size

    def _search(self, query: str, num: int = None, return_score: bool = False):
        if num is None:
            num = self.topk
        query_emb = self.encoder.encode(query)
        scores, idxs = self.index.search(query_emb, k=num)
        idxs = idxs[0]
        scores = scores[0]
        results = load_docs(self.corpus, idxs)
        if return_score:
            return results, scores.tolist()
        else:
            return results

    def _batch_search(self, query_list: List[str], num: int = None, return_score: bool = False):
        if isinstance(query_list, str):
            query_list = [query_list]
        if num is None:
            num = self.topk
        
        results = []
        scores = []
        for start_idx in tqdm(range(0, len(query_list), self.batch_size), desc='Retrieval process: '):
            query_batch = query_list[start_idx:start_idx + self.batch_size]
            batch_emb = self.encoder.encode(query_batch)
            batch_scores, batch_idxs = self.index.search(batch_emb, k=num)
            batch_scores = batch_scores.tolist()
            batch_idxs = batch_idxs.tolist()

            # load_docs is not vectorized, but is a python list approach
            flat_idxs = sum(batch_idxs, [])
            batch_results = load_docs(self.corpus, flat_idxs)
            # chunk them back
            batch_results = [batch_results[i*num : (i+1)*num] for i in range(len(batch_idxs))]
            
            results.extend(batch_results)
            scores.extend(batch_scores)
            
            del batch_emb, batch_scores, batch_idxs, query_batch, flat_idxs, batch_results
            torch.cuda.empty_cache()
            
        if return_score:
            return results, scores
        else:
            return results

def get_retriever(config):
    if config.retrieval_method == "bm25":
        # 暂不考虑bm25
        # return BM25Retriever(config)
        pass
    else:
        return DenseRetriever(config)


#####################################
# FastAPI server with async queue processing
#####################################

class Config:
    """
    Minimal config class (simulating your argparse) 
    Replace this with your real arguments or load them dynamically.
    """
    def __init__(
        self, 
        retrieval_method: str = "e5", 
        retrieval_topk: int = 5,
        index_path: str = "./index/e5_Flat.index",
        corpus_path: str = "./data/corpus.jsonl",
        dataset_path: str = "./data",
        data_split: str = "train",
        faiss_gpu: bool = True,
        retrieval_model_path: str = "./model",
        retrieval_pooling_method: str = "mean",
        retrieval_query_max_length: int = 256,
        retrieval_use_fp16: bool = False,
        retrieval_batch_size: int = 128,
        gpu_id: int = 0
    ):
        self.retrieval_method = retrieval_method
        self.retrieval_topk = retrieval_topk
        self.index_path = index_path
        self.corpus_path = corpus_path
        self.dataset_path = dataset_path
        self.data_split = data_split
        self.faiss_gpu = faiss_gpu
        self.retrieval_model_path = retrieval_model_path
        self.retrieval_pooling_method = retrieval_pooling_method
        self.retrieval_query_max_length = retrieval_query_max_length
        self.retrieval_use_fp16 = retrieval_use_fp16
        self.retrieval_batch_size = retrieval_batch_size
        self.gpu_id = gpu_id


class QueryRequest(BaseModel):
    queries: List[str]
    topk: Optional[int] = None
    return_scores: bool = False


class QueryTask:
    """查询任务类，用于队列处理"""
    def __init__(self, queries: List[str], topk: int, return_scores: bool):
        self.queries = queries
        self.topk = topk
        self.return_scores = return_scores
        self.future = asyncio.Future()
        self.timestamp = datetime.now()


class AsyncBatchProcessor:
    """异步批处理器，用于高效处理并发请求"""
    
    def __init__(self, retriever, max_batch_size: int = 32, max_wait_time: float = 0.05):
        """
        Args:
            retriever: 检索器实例
            max_batch_size: 最大批处理大小（累积多少个单一查询后进行批处理）
            max_wait_time: 最大等待时间（秒），超过此时间即使未达到max_batch_size也会处理
        """
        self.retriever = retriever
        self.max_batch_size = max_batch_size
        self.max_wait_time = max_wait_time
        self.queue = deque()
        self.processing = False
        self.lock = asyncio.Lock()
        self.stats = {
            'total_requests': 0,
            'total_queries': 0,
            'batch_count': 0
        }
        
    async def add_task(self, task: QueryTask):
        """添加任务到队列"""
        async with self.lock:
            self.queue.append(task)
            self.stats['total_requests'] += 1
            self.stats['total_queries'] += len(task.queries)
            
        # 触发处理
        if not self.processing:
            asyncio.create_task(self._process_queue())
            
    async def _process_queue(self):
        """处理队列中的任务"""
        async with self.lock:
            if self.processing:
                return
            self.processing = True
            
        try:
            while True:
                # 等待一小段时间，看是否有更多请求进来
                await asyncio.sleep(self.max_wait_time)
                
                async with self.lock:
                    if not self.queue:
                        break
                        
                    # 收集待处理的任务
                    tasks_to_process = []
                    total_queries = 0
                    
                    while self.queue and total_queries < self.max_batch_size:
                        task = self.queue[0]
                        if total_queries + len(task.queries) <= self.max_batch_size:
                            tasks_to_process.append(self.queue.popleft())
                            total_queries += len(task.queries)
                        else:
                            # 如果加上这个任务会超过max_batch_size，先处理已有的
                            if tasks_to_process:
                                break
                            else:
                                # 如果是第一个任务就超过了，也要处理
                                tasks_to_process.append(self.queue.popleft())
                                total_queries += len(task.queries)
                                break
                
                if tasks_to_process:
                    # 在锁外执行实际的检索操作
                    await self._process_batch(tasks_to_process)
                    
        finally:
            async with self.lock:
                self.processing = False
                # 如果队列中还有任务，继续处理
                if self.queue:
                    asyncio.create_task(self._process_queue())
    
    async def _process_batch(self, tasks: List[QueryTask]):
        """批量处理任务"""
        try:
            # 将所有查询合并成一个大批次
            all_queries = []
            task_query_counts = []
            topk = tasks[0].topk  # 假设所有任务的topk相同
            return_scores = tasks[0].return_scores
            
            for task in tasks:
                all_queries.extend(task.queries)
                task_query_counts.append(len(task.queries))
            
            # 在executor中执行同步的检索操作
            loop = asyncio.get_event_loop()
            if return_scores:
                results, scores = await loop.run_in_executor(
                    None,
                    lambda: self.retriever.batch_search(
                        all_queries, num=topk, return_score=True
                    )
                )
            else:
                results = await loop.run_in_executor(
                    None,
                    lambda: self.retriever.batch_search(
                        all_queries, num=topk, return_score=False
                    )
                )
                scores = None
            
            # 将结果分配给各个任务
            start_idx = 0
            for i, task in enumerate(tasks):
                end_idx = start_idx + task_query_counts[i]
                task_results = results[start_idx:end_idx]
                
                if return_scores:
                    task_scores = scores[start_idx:end_idx]
                    task.future.set_result((task_results, task_scores))
                else:
                    task.future.set_result(task_results)
                    
                start_idx = end_idx
            
            self.stats['batch_count'] += 1
            
        except Exception as e:
            # 如果出错，通知所有任务
            for task in tasks:
                if not task.future.done():
                    task.future.set_exception(e)


# 全局变量
app = FastAPI()
retriever = None
batch_processor = None


@app.post("/retrieve")
async def retrieve_endpoint(request: QueryRequest):
    """
    Endpoint that accepts queries and performs retrieval.
    支持高并发的单一查询请求
    """
    if not request.topk:
        request.topk = config.retrieval_topk
    
    # 创建任务
    task = QueryTask(
        queries=request.queries,
        topk=request.topk,
        return_scores=request.return_scores
    )
    
    # 添加到批处理队列
    await batch_processor.add_task(task)
    
    # 等待结果
    try:
        if request.return_scores:
            results, scores = await task.future
        else:
            results = await task.future
            scores = None
    except Exception as e:
        return {"error": str(e)}, 500
    
    # 格式化响应
    resp = []
    for i, single_result in enumerate(results):
        if request.return_scores:
            combined = []
            for doc, score in zip(single_result, scores[i]):
                combined.append({"document": doc, "score": score})
            resp.append(combined)
        else:
            resp.append(single_result)
    
    return {"result": resp}


@app.get("/stats")
async def stats_endpoint():
    """获取服务统计信息"""
    physical_gpu = os.environ.get('CUDA_VISIBLE_DEVICES', 'N/A')
    return {
        "stats": batch_processor.stats,
        "queue_size": len(batch_processor.queue),
        "logical_gpu_id": config.gpu_id,
        "physical_gpu_id": physical_gpu,
        "retrieval_method": config.retrieval_method
    }


@app.get("/health")
async def health_check():
    """健康检查端点"""
    physical_gpu = os.environ.get('CUDA_VISIBLE_DEVICES', 'N/A')
    return {
        "status": "healthy", 
        "logical_gpu_id": config.gpu_id,
        "physical_gpu_id": physical_gpu
    }


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Launch the local faiss retriever with high concurrency support.")
    parser.add_argument("--index_path", type=str, default="/home/peterjin/mnt/index/wiki-18/e5_Flat.index", help="Corpus indexing file.")
    parser.add_argument("--corpus_path", type=str, default="/home/peterjin/mnt/data/retrieval-corpus/wiki-18.jsonl", help="Local corpus file.")
    parser.add_argument("--topk", type=int, default=3, help="Number of retrieved passages for one query.")
    parser.add_argument("--retriever_name", type=str, default="e5", help="Name of the retriever model.")
    parser.add_argument("--retriever_model", type=str, default="intfloat/e5-base-v2", help="Path of the retriever model.")
    parser.add_argument('--faiss_gpu', action='store_true', help='Use GPU for computation')
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use (0 or 1 for dual 3090 setup)")
    parser.add_argument("--port", type=int, default=8000, help="Port number for the FastAPI server.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address for the FastAPI server.")
    parser.add_argument("--max_batch_size", type=int, default=32, help="Maximum batch size for processing concurrent requests")
    parser.add_argument("--max_wait_time", type=float, default=0.05, help="Maximum wait time (seconds) before processing batch")

    args = parser.parse_args()
    
    # 设置CUDA设备
    # 保存原始GPU ID用于显示
    physical_gpu_id = args.gpu_id
    os.environ['CUDA_VISIBLE_DEVICES'] = str(physical_gpu_id)
    print(f"设置CUDA_VISIBLE_DEVICES={physical_gpu_id} (物理GPU)")
    
    # 重要：设置CUDA_VISIBLE_DEVICES后，PyTorch中的设备ID会重新映射
    # 物理GPU ID -> 逻辑GPU ID 0
    args.gpu_id = 0
    print(f"使用逻辑GPU ID: {args.gpu_id}")
    
    # 构建配置
    config = Config(
        retrieval_method = args.retriever_name,
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        retrieval_topk=args.topk,
        faiss_gpu=args.faiss_gpu,
        retrieval_model_path=args.retriever_model,
        retrieval_pooling_method="mean",
        retrieval_query_max_length=256,
        retrieval_use_fp16=True,
        retrieval_batch_size=512,
        gpu_id=args.gpu_id
    )

    # 实例化全局检索器
    print(f"正在初始化检索器（GPU {args.gpu_id}）...")
    retriever = get_retriever(config)
    print("检索器初始化完成")
    
    # 创建批处理器
    batch_processor = AsyncBatchProcessor(
        retriever=retriever,
        max_batch_size=args.max_batch_size,
        max_wait_time=args.max_wait_time
    )
    print(f"批处理器已创建 (max_batch_size={args.max_batch_size}, max_wait_time={args.max_wait_time}s)")
    
    # 启动服务器
    print(f"启动服务器: {args.host}:{args.port}")
    print(f"物理GPU: {physical_gpu_id}, 逻辑GPU: {args.gpu_id}")
    print(f"高并发优化: 启用 (异步批处理)")
    
    uvicorn.run(
        app, 
        host=args.host, 
        port=args.port,
        workers=1  # 只使用单worker
    )

