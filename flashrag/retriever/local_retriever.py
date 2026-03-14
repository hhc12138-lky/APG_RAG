import json
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import warnings
from typing import List, Dict
from tqdm import tqdm
from flashrag.utils import get_reranker
from flashrag.retriever.utils import load_corpus, load_docs
from flashrag.retriever.encoder import Encoder, STEncoder
from flashrag.retriever.base_retriever import *

class BM25Retriever(BaseRetriever):
    r"""BM25 retriever based on pre-built pyserini index."""

    def __init__(self, config):
        super().__init__(config)
        self.backend = config['bm25_backend']

        if self.backend == 'pyserini':
            # Warning: the method based on pyserini will be deprecated
            from pyserini.search.lucene import LuceneSearcher # type: ignore

            self.searcher = LuceneSearcher(self.index_path)
            self.contain_doc = self._check_contain_doc()
            if not self.contain_doc:
                self.corpus = load_corpus(self.corpus_path)
            self.max_process_num = 8
        elif self.backend == 'bm25s':
            import Stemmer
            import bm25s

            self.stemmer = Stemmer.Stemmer('english')
            self.searcher = bm25s.BM25.load(self.index_path, mmap=True, load_corpus=True)
            self.searcher.backend = 'numba'
            
        else:
            assert False, 'Invalid bm25 backend!'

    def _check_contain_doc(self):
        r"""Check if the index contains document content"""
        return self.searcher.doc(0).raw() is not None

    def _search(self, query: str, num: int = None, return_score=False) -> List[Dict[str, str]]:
        if num is None:
            num = self.topk
        if self.backend == 'pyserini': 
            hits = self.searcher.search(query, num)
            if len(hits) < 1:
                if return_score:
                    return [], []
                else:
                    return []

            scores = [hit.score for hit in hits]
            if len(hits) < num:
                warnings.warn("Not enough documents retrieved!")
            else:
                hits = hits[:num]

            if self.contain_doc:
                all_contents = [json.loads(self.searcher.doc(hit.docid).raw())["contents"] for hit in hits]
                results = [
                    {
                        "title": content.split("\n")[0].strip('"'),
                        "text": "\n".join(content.split("\n")[1:]),
                        "contents": content,
                    }
                    for content in all_contents
                ]
            else:
                results = load_docs(self.corpus, [hit.docid for hit in hits])
        elif self.backend == 'bm25s':
            import bm25s 
            query_tokens = bm25s.tokenize([query], stemmer=self.stemmer)
            results, scores = self.searcher.retrieve(query_tokens, k=num)
            results = results[0]
            scores = scores[0]
        else:
            assert False, 'Invalid bm25 backend!'

        if return_score:
            return results, scores
        else:
            return results

    def _batch_search(self, query_list, num: int = None, return_score=False):
        if self.backend == 'pyserini': 
            # TODO: modify batch method
            results = []
            scores = []
            for query in query_list:
                item_result, item_score = self._search(query, num, True)
                results.append(item_result)
                scores.append(item_score)
        elif self.backend == 'bm25s':
            import bm25s
            query_tokens = bm25s.tokenize(query_list, stemmer=self.stemmer)
            results, scores = self.searcher.retrieve(query_tokens, k=num)
        else:
            assert False, 'Invalid bm25 backend!'

        if return_score:
            return results, scores
        else:
            return results


class DenseRetriever(BaseRetriever):
    
    r"""Dense retriever based on pre-built faiss index."""

    def __init__(self, config: dict):
        
        import faiss
        
        super().__init__(config)
        if not os.path.exists(self.index_path):
            raise Warning(f"Index file {self.index_path} does not exist!")
        self.index = faiss.read_index(self.index_path)
        if config["faiss_gpu"]:
            co = faiss.GpuMultipleClonerOptions()
            co.useFloat16 = True
            co.shard = True
            self.index = faiss.index_cpu_to_all_gpus(self.index, co=co)

        self.corpus = load_corpus(self.corpus_path)
        self.topk = config["retrieval_topk"]
        self.batch_size = config["retrieval_batch_size"]
        self.instruction = config["instruction"]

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
        

    def _search(self, query: str, num: int = None, return_score=False):
        if num is None:
            num = self.topk
        query_emb = self.encoder.encode(query)
        scores, idxs = self.index.search(query_emb, k=num)
        scores = scores.tolist()
        idxs = idxs[0]
        scores = scores[0]

        results = load_docs(self.corpus, idxs)
        if return_score:
            return results, scores
        else:
            return results

    def _batch_search(self, query_list: List[str], num: int = None, return_score=False):
        if isinstance(query_list, str):
            query_list = [query_list]
        if num is None:
            num = self.topk

        batch_size = self.batch_size

        results = []
        scores = []

        for start_idx in tqdm(range(0, len(query_list), batch_size), desc="Retrieval process: "):
            query_batch = query_list[start_idx : start_idx + batch_size]
            batch_emb = self.encoder.encode(query_batch)
            batch_scores, batch_idxs = self.index.search(batch_emb, k=num)
            batch_scores = batch_scores.tolist()
            batch_idxs = batch_idxs.tolist()

            flat_idxs = sum(batch_idxs, [])
            batch_results = load_docs(self.corpus, flat_idxs)
            batch_results = [batch_results[i * num : (i + 1) * num] for i in range(len(batch_idxs))]

            scores.extend(batch_scores)
            results.extend(batch_results)

        if return_score:
            return results, scores
        else:
            return results
        
  