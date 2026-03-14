import json
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from tqdm import tqdm
from flashrag.retriever.utils import load_corpus, load_docs
from flashrag.retriever.encoder import Encoder, STEncoder
from flashrag.retriever.base_retriever import BaseRetriever
import torch
import faiss
import numpy as np
import time

'''
faiss作为cos检索 snn作为补充
'''

class SnnRetrieverBase(BaseRetriever):
    def __init__(self, config: dict):
        super().__init__(config)
        
        # 设置计算设备
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 设置语料库
        self.corpus = load_corpus(self.corpus_path) # dataset类
        
        # 设置faiss检索器
        start_time = time.time()
        self.index = faiss.read_index(self.index_path)
        end_time = time.time()
        print(f"index加载时长：{end_time-start_time}")

        # 设置基本参数
        self.retrieval_batch_size = config["retrieval_batch_size"]
        self.instruction = config["instruction"]

        # 设置嵌入模型
        if config["use_sentence_transformer"]:
            self.encoder = STEncoder(
                model_name=self.retrieval_method,
                model_path=config["retrieval_model_path"],
                max_length=config["retrieval_query_max_length"],
                use_fp16=config["retrieval_use_fp16"],
                instruction=self.instruction,
            )
        else:
            self.encoder = Encoder(
                model_name=self.retrieval_method,
                model_path=config["retrieval_model_path"],
                pooling_method=config["retrieval_pooling_method"],
                max_length=config["retrieval_query_max_length"],
                use_fp16=config["retrieval_use_fp16"],
                instruction=self.instruction,
            )
        
    def snn_nearst_idxs(self, cos_idxs, cos_scores, part_corpus_embs, norm_k, top_k): 
        '''
        使用faiss index作为cos检索基础 由于外部batch处理更快 faiss的检索与向量还原已在外部实现通过cos_idxs, cos_scores, part_corpus_embs传入
        在'q_emb检索到的cos最相似的前k1*50个向量'这个范围内进行snn检索
        '''
        # 1. 和q_emb相似的前k1个向量
        sim_embs = part_corpus_embs[:norm_k]
        
        # 2. sim_embs(k1, embedding_dim)和corpus_embs(part_corpus_embs, embedding_dim) 计算corpus_cos_sim
        corpus_cos_sim = torch.matmul(sim_embs, part_corpus_embs.T)  # (k1, part_corpus_embs)

        # 3. cos_scores复制扩展维度后和corpus_cos_sim相加 然后按照k1的维度相加 再/2k1
        nearest_scores_expanded = torch.from_numpy(cos_scores[:norm_k]).unsqueeze(1).expand(-1, part_corpus_embs.size(0)) # 对应snn公式中的cos相加操作
        sum_scores = nearest_scores_expanded.cpu().numpy() + corpus_cos_sim.cpu().numpy()  # 对应snn公式中的k1个元素求和操作 (k1,part_corpus_embs)
        snn_sims = np.sum(sum_scores, axis=0) / (2 * norm_k)  # (part_corpus_embs,) 对应snn公式中的均值操作
        
        # 4. 计算最终分数
        def margin(cos_sims, snn_sims, type):
            '''
            type: absolute relative ratio
            '''
            if type == "ratio":
                final_socres = cos_sims / snn_sims
            elif type == "relative":
                final_socres = cos_sims - snn_sims
            elif type == "absolute":
                final_socres = cos_sims 
            return final_socres
            
        final_scores = margin(cos_scores, snn_sims, type="ratio")
    
        # 5. 选出 top-k2 返回下标和分数    snn_k2_idxs注意要映射回原始idx
        snn_k2_scores, snn_k2_idxs = torch.topk(torch.from_numpy(final_scores), top_k, dim=0, largest=True, sorted=True)  
        snn_k2_scores, snn_k2_idxs = snn_k2_scores.squeeze().cpu().numpy(), cos_idxs[snn_k2_idxs.squeeze().cpu().numpy()] # (k2,)

        torch.cuda.empty_cache()
        return snn_k2_idxs, snn_k2_scores, cos_idxs[:top_k]
        

        
