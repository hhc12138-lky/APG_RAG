import json
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from typing import List
from tqdm import tqdm
import numpy as np
from flashrag.retriever.utils import load_docs
from flashrag.config import Config
import torch
from apg_ppl.src.snnRetriever.snn_retriever_base import SnnRetrieverBase
import spacy
import re


"""本snn仅仅用于实现相关/干扰文档的生成，核心公式：
Score(q, \hat{x}) = \frac{\cos(q, \hat{x})}{s_{NN}(q, \hat{x})}, \quad \hat{x} \in nn_{k_1}(q)

s_{NN}(q, \hat{x}) = \frac{1}{2k_2} \sum_{z \in nn_{k_2}(q)} \cos(q, z) + \cos(\hat{x}, z)
"""

class SnnRetriever(SnnRetrieverBase):
    def __init__(self, config: dict):
        super().__init__(config)     
        
        self.primary_k = config["primary_k"]    # 对应论文公式中的k1  
        self.norm_k = config["norm_k"]          # 对应论文公式中的k2
        self.top_k = config["retrieval_topk"] 
        
    
    def snn_nearst_embs_idxs(self, q_embs,return_type="original"):
        '''
        返回cos和snn的索引几个，unduplicated就是包含snn去重的合并结果，original就是分开的没去重的
        '''
        # self.index.search批处理会更快 所以先批检索
        batch_scores, batch_idxs = self.index.search(q_embs,k=self.norm_k * self.primary_k)
        # 获取对应的向量
        batch_reconstructed_vectors = []
        # 遍历 batch_idxs，提取每个 batch 中的向量
        for idxs in batch_idxs:
            # 对于每个 batch，提取对应的向量
            vectors = torch.from_numpy(np.array([self.index.reconstruct(int(idx)) for idx in idxs if idx != -1])).to(self.device)
            batch_reconstructed_vectors.append(vectors)
        
        batch_nearst_corpus_idxs_unduplicated = []
        batch_nearst_corpus_idxs_original = []
        # 将给定的batch的数据一个个遍历处理
        for i in range(len(batch_idxs)):
            # 1. 获取snn结果
            cos_idxs = batch_idxs[i]
            cos_scores = batch_scores[i]
            vectors = batch_reconstructed_vectors[i]
            top_k2_idxs, top_k2_scores, cos_k2_idxs = self.snn_nearst_idxs(cos_idxs=cos_idxs,cos_scores=cos_scores,
                                                                           part_corpus_embs=vectors,norm_k=self.norm_k,top_k=self.top_k)
            
            # 2. 返回cos_k2_idxs 和 去重后/不去重 的top_k2_idxs
            additional_idxs = []
            for idx in top_k2_idxs:
                if idx not in cos_k2_idxs:
                    additional_idxs.append(idx)
            batch_nearst_corpus_idxs_unduplicated.append([cos_k2_idxs.tolist(), additional_idxs])
            batch_nearst_corpus_idxs_original.append([cos_k2_idxs.tolist(), top_k2_idxs.tolist()])

    
        torch.cuda.empty_cache()
        if return_type == "unduplicated":
            return batch_nearst_corpus_idxs_unduplicated 
        elif return_type == "original":
            return batch_nearst_corpus_idxs_original

    def batch_search(self, query_list: List[str]):
        """
        批量检索接口。
        
        - 输入一批查询文本，将其编码为向量后使用 SNN 检索得到每条查询对应的候选文档下标。
        - 不再进行句子级别的重排序与顺序拼接结果，而是分别取出 cos 检索结果与 snn 检索结果对应的完整文档。
        - 对于每条查询，并行返回两种检索结果：
          - `cos`: 只由余弦相似度得到的检索结果列表；
          - `snn`: 由 SNN 归一化后的检索结果列表。
        - 每种结果列表中的元素均为：
          `{"id": <文档唯一标识或索引>, "content": <文档全文内容>}`。
        
        Args:
            query_list (List[str]): 查询列表或单条查询字符串。
        
        Returns:
            Tuple[List[List[dict]], List[List[dict]]]: 
                第一个列表为所有查询对应的 cos 检索结果；
                第二个列表为所有查询对应的 snn 检索结果。
                其中内部列表元素均为包含 `id` 和 `content` 字段的字典。
        """
        if isinstance(query_list, str):
            query_list = [query_list]
        batch_size = self.retrieval_batch_size
        
        all_cos_results = []
        all_snn_results = []
        
        for start_idx in tqdm(range(0, len(query_list), batch_size), desc="Retrieval process: "):
            # 问题转为嵌入向量
            query_batch = query_list[start_idx : start_idx + batch_size]
            
            batch_emb = torch.from_numpy(self.encoder.encode(query_batch))  # 这里encode引用utils会报出Use `query: ` as retreival instruction
            batch_emb = batch_emb / batch_emb.norm(dim=-1, keepdim=True) 
            
            # snn 检索，返回的是 [cos_idxs, snn_idxs] 结构的下标列表
            batch_corpus_idxs = self.snn_nearst_embs_idxs(q_embs=batch_emb)
            
            # 分别按照 cos 和 snn 下标从语料中取出完整文档内容
            for cos_idxs, snn_idxs in batch_corpus_idxs:
                cos_idxs = list(cos_idxs)
                snn_idxs = list(snn_idxs)

                # 可能存在某一路为空的情况，这里分别处理
                cos_docs = load_docs(self.corpus, cos_idxs) if len(cos_idxs) > 0 else []
                snn_docs = load_docs(self.corpus, snn_idxs) if len(snn_idxs) > 0 else []

                cos_results = []
                for idx, doc in zip(cos_idxs, cos_docs):
                    content = doc.get("contents", doc.get("content", ""))
                    doc_id = doc.get("id", idx)
                    cos_results.append({
                        "id": doc_id,
                        "content": content
                    })

                snn_results = []
                for idx, doc in zip(snn_idxs, snn_docs):
                    content = doc.get("contents", doc.get("content", ""))
                    doc_id = doc.get("id", idx)
                    snn_results.append({
                        "id": doc_id,
                        "content": content
                    })

                all_cos_results.append(cos_results)
                all_snn_results.append(snn_results)
            
        torch.cuda.empty_cache()        
        return all_cos_results, all_snn_results
    
    def batch_search_only_cos(self, query_list: List[str]):
        """
        仅使用余弦相似度（FAISS 索引）进行批量检索的接口。
        
        - 输入一批查询文本，将其编码为向量后直接使用索引进行余弦检索。
        - 不使用 SNN 归一化，仅返回基于余弦相似度的检索结果。
        - 对于每条查询，返回一个文档列表，元素格式为：
          `{"id": <文档唯一标识或索引>, "content": <文档全文内容>}`。
        
        Args:
            query_list (List[str]): 查询列表或单条查询字符串。
        
        Returns:
            List[List[dict]]: 
                外层列表对应每条查询；
                内层列表为该查询的 cos 检索结果，每个元素包含 `id` 和 `content` 字段。
        """
        if isinstance(query_list, str):
            query_list = [query_list]
        batch_size = self.retrieval_batch_size

        all_cos_results = []

        for start_idx in tqdm(range(0, len(query_list), batch_size), desc="Retrieval process (cos only): "):
            # 问题转为嵌入向量
            query_batch = query_list[start_idx : start_idx + batch_size]

            batch_emb = torch.from_numpy(self.encoder.encode(query_batch))
            batch_emb = batch_emb / batch_emb.norm(dim=-1, keepdim=True)

            # 直接基于余弦相似度的索引检索
            batch_scores, batch_idxs = self.index.search(batch_emb, k=self.top_k)

            for idxs in batch_idxs:
                idxs = list(idxs)
                # 过滤掉可能的 -1 占位
                valid_idxs = [idx for idx in idxs if idx != -1]
                if len(valid_idxs) == 0:
                    all_cos_results.append([])
                    continue

                cos_docs = load_docs(self.corpus, valid_idxs)

                cos_results = []
                for idx, doc in zip(valid_idxs, cos_docs):
                    content = doc.get("contents", doc.get("content", ""))
                    doc_id = doc.get("id", idx)
                    cos_results.append({
                        "id": doc_id,
                        "content": content
                    })

                all_cos_results.append(cos_results)

        torch.cuda.empty_cache()
        return all_cos_results
    
    
    def batch_search_forTempAblation(self, query_list: List[str]):
        '''用于消融实验，没有句子级别重排序。只有纯cos、纯snn、以及纯交集、纯cos+snn的去重。仅仅返回索引'''
        if isinstance(query_list, str):
            query_list = [query_list]
        batch_size = self.retrieval_batch_size

        results = []

        for start_idx in tqdm(range(0, len(query_list), batch_size), desc="Retrieval process: "):
            # 问题转为嵌入向量
            query_batch = query_list[start_idx : start_idx + batch_size]
            
            batch_emb = torch.from_numpy(self.encoder.encode(query_batch)) # 这里encode引用utils会报出Use `query: ` as retreival instruction
            batch_emb = batch_emb / batch_emb.norm(dim=-1, keepdim=True) 
            
            # 返回k2个cos检索结果 和 k2个snn检索结果，这里要求返回的都是完整的、没有去重的
            batch_corpus_idxs = self.snn_nearst_embs_idxs(q_embs=batch_emb,return_type="original")
            
            cos_k2_idxs = [item[0] for item in batch_corpus_idxs]
            snn_k2_idxs = [item[1] for item in batch_corpus_idxs]

            # # === 实验1. 纯cos检索结果 ===
            # flat_idxs_cos = sum(cos_k2_idxs, [])
            # batch_results_1d_cos = load_docs(self.corpus, flat_idxs_cos)
            # batch_results = [batch_results_1d_cos[i * self.top_k : (i + 1) * self.top_k] for i in range(len(cos_k2_idxs))]
            
            # # === 实验2. 纯snn检索结果 === 
            # flat_idxs_snn = sum(snn_k2_idxs, [])
            # batch_results_1d_snn = load_docs(self.corpus, flat_idxs_snn)
            # batch_results = [batch_results_1d_snn[i * self.top_k : (i + 1) * self.top_k] for i in range(len(snn_k2_idxs))]
            
            # === 实验3. cos和snn交集检索结果 === 
            batch_same_idxs = []
            for cos_idxs,snn_idxs in zip(cos_k2_idxs,snn_k2_idxs):
                same_idxs = list(set(cos_idxs) & set(snn_idxs))
                batch_same_idxs.append(same_idxs)
            # 过程记录
            # 统计每个样本中相同索引的个数
            batch_same_idxs_len = [len(item) for item in batch_same_idxs]
            flat_idxs = sum(snn_k2_idxs, [])
            batch_results_1d = load_docs(self.corpus, flat_idxs)
            # 按照记录的长度进行分割
            batch_results,i = [],0
            for length in batch_same_idxs_len:
                batch_results.append(batch_results_1d[i:i+length])
                i += length
            
            # # === 实验4. cos + snn 去重合并 === 
            # batch_union_idxs = []
            # for cos_idxs, snn_idxs in zip(cos_k2_idxs, snn_k2_idxs):
            #     # 按照cos顺序添加，不重复
            #     union = []
            #     seen = set()
            #     for idx in cos_idxs + snn_idxs:
            #         if idx not in seen:
            #             union.append(idx)
            #             seen.add(idx)
            #     batch_union_idxs.append(union)
            # flat_idxs_union = sum(batch_union_idxs, [])
            # # 按照union index提取文档
            # batch_results_1d_union = load_docs(self.corpus, flat_idxs_union)
            # # 按照记录的长度进行分割
            # batch_results = []
            # i = 0
            # for union_idxs in batch_union_idxs:
            #     length = len(union_idxs)
            #     batch_results.append(batch_results_1d_union[i:i+length])
            #     i += length
            
            results.extend(batch_results)
            
        torch.cuda.empty_cache()        
        return results

# 示例：本地测试用法（请根据自己环境填写路径等配置）
if __name__ == "__main__":
    # 1. 构造最小可用配置（仅保留本文件和基础检索真正会用到的字段）
    example_config = {
        # === 索引与语料 ===
        # 完整索引
        # "corpus_path": "/root/mount/FlashRAG/FlashRAG_datasets/corpus/retrieval-corpus/wiki_dpr_100w/wiki_dump.jsonl",
        # "index_path" : "/root/mount/FlashRAG/FlashRAG_datasets/corpus/retrieval-corpus/wiki18_100w_e5_index/data00/jiajie_jin/flashrag_indexes/wiki_dpr_100w/e5_flat_inner.index",
        # 测试用
        "corpus_path": "/root/mount/FlashRAG/FlashRAG_datasets/debug/wiki1w_corpus/debug_wiki_dump_1w.jsonl",
        "index_path" : "/root/mount/FlashRAG/FlashRAG_datasets/debug/wiki1w_corpus/e5_Flat_indexes/e5_Flat.index",
        
        
        # === 检索相关 ===
        "retrieval_method": "e5",                      # 与构建索引时使用的 encoder 保持一致
        "retrieval_model_path": "/root/mount/Models/e5-base-v2",
        "retrieval_query_max_length": 512,
        "retrieval_use_fp16": True,
        "retrieval_pooling_method": "mean",            # 若使用 Encoder 时需要
        "use_sentence_transformer": False,             # 若使用 STEncoder，则设为 True
        "instruction": "query: ",                     # e5 系列常用指令前缀

        # === batch 相关 ===
        "retrieval_batch_size": 4,

        # === SNN 相关超参 ===
        "primary_k": 50,   # 论文中的 k1（主检索 top-k）
        "norm_k": 10,      # 论文中的 k2（归一化时使用的近邻数）
        "retrieval_topk": 5,        # 最终返回的 top-k 文档数
    }

    # 2. 初始化检索器
    config = Config("/root/mount/ReasoningRAG/APG_RAG/apg_ppl/my_config.yaml", example_config)
    retriever = SnnRetriever(config)

    # 3. 构造示例查询并调用 batch_search
    demo_queries = [
        "Who wrote the novel 1984?",
        "What is the capital of France?",
    ]

    cos_results, snn_results = retriever.batch_search(demo_queries)

    # 4. 简单打印前若干条结果结构
    for qi, q in enumerate(demo_queries):
        print(f"\nQuery[{qi}]: {q}")
        print("  COS results:")
        for item in cos_results[qi][:3]:
            print(f"    - id: {item['id']}, content preview: {item['content'][:80]}...")

        print("  SNN results:")
        for item in snn_results[qi][:3]:
            print(f"    - id: {item['id']}, content preview: {item['content'][:80]}...")