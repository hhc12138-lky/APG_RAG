import os
import faiss
import json
import warnings
import numpy as np
from typing import cast
import shutil
import subprocess
import argparse
import datasets
import torch
from tqdm import tqdm
from flashrag.retriever.utils import load_model, load_corpus, pooling


class Index_Builder:
    r"""A tool class used to build an index used in retrieval."""

    def __init__(
        self,
        retrieval_method,
        model_path,
        corpus_path,
        save_dir,
        max_length,
        batch_size,
        use_fp16,
        pooling_method,
        faiss_type=None,
        embedding_path=None,
        save_embedding=False,
        faiss_gpu=False,
        use_sentence_transformer=False,
        bm25_backend="bm25s",
    ):

        self.retrieval_method = retrieval_method.lower()
        self.model_path = model_path
        self.corpus_path = corpus_path
        self.save_dir = save_dir
        self.max_length = max_length
        self.batch_size = batch_size
        self.use_fp16 = use_fp16
        self.pooling_method = pooling_method
        self.faiss_type = faiss_type if faiss_type is not None else "Flat"
        self.embedding_path = embedding_path
        self.save_embedding = save_embedding
        self.faiss_gpu = faiss_gpu
        self.use_sentence_transformer = use_sentence_transformer
        self.bm25_backend = bm25_backend

        self.gpu_num = torch.cuda.device_count()
        # prepare save dir
        print(self.save_dir)
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        else:
            if not self._check_dir(self.save_dir):
                warnings.warn(
                    "Some files already exists in save dir and may be overwritten.",
                    UserWarning,
                )

        self.index_save_path = os.path.join(
            self.save_dir, f"{self.retrieval_method}_{self.faiss_type}.index"
        )

        self.embedding_save_path = os.path.join(
            self.save_dir, f"emb_{self.retrieval_method}.memmap"
        )

        self.corpus = load_corpus(self.corpus_path)

        print("Finish loading...")

    @staticmethod
    def _check_dir(dir_path):
        r"""Check if the dir path exists and if there is content."""

        if os.path.isdir(dir_path):
            if len(os.listdir(dir_path)) > 0:
                return False
        else:
            os.makedirs(dir_path, exist_ok=True)
        return True

    def build_index(self):
        r"""Constructing different indexes based on selective retrieval method."""
        if self.retrieval_method == "bm25":
            if self.bm25_backend == "pyserini":
                self.build_bm25_index_pyserini()
            elif self.bm25_backend == "bm25s":
                self.build_bm25_index_bm25s()
            else:
                assert False, "Invalid bm25 backend!"
        else:
            self.build_dense_index()

    def build_bm25_index_pyserini(self):
        """Building BM25 index based on Pyserini library.

        Reference: https://github.com/castorini/pyserini/blob/master/docs/usage-index.md#building-a-bm25-index-direct-java-implementation
        """

        # to use pyserini pipeline, we first need to place jsonl file in the folder
        self.save_dir = os.path.join(self.save_dir, "bm25")
        os.makedirs(self.save_dir, exist_ok=True)
        temp_dir = self.save_dir + "/temp"
        temp_file_path = temp_dir + "/temp.jsonl"
        os.makedirs(temp_dir)
        shutil.copyfile(self.corpus_path, temp_file_path)

        print("Start building bm25 index...")
        pyserini_args = [
            "--collection",
            "JsonCollection",
            "--input",
            temp_dir,
            "--index",
            self.save_dir,
            "--generator",
            "DefaultLuceneDocumentGenerator",
            "--threads",
            "1",
        ]

        subprocess.run(["python", "-m", "pyserini.index.lucene"] + pyserini_args)

        shutil.rmtree(temp_dir)

        print("Finish!")

    def build_bm25_index_bm25s(self):
        """Building BM25 index based on bm25s library."""

        import bm25s

        self.save_dir = os.path.join(self.save_dir, "bm25")
        os.makedirs(self.save_dir, exist_ok=True)

        corpus = datasets.load_dataset(
            "json", data_files=self.corpus_path, split="train"
        )
        corpus_text = corpus["contents"]
        retriever = bm25s.BM25(corpus=corpus, backend="numba")
        retriever.index(corpus_text)
        retriever.save(self.save_dir, corpus=corpus)

        print("Finish!")

    def _load_embedding(self, embedding_path, corpus_size, hidden_size):
        all_embeddings = np.memmap(embedding_path, mode="r", dtype=np.float32).reshape(
            corpus_size, hidden_size
        )
        return all_embeddings

    def _save_embedding(self, all_embeddings):
        memmap = np.memmap(
            self.embedding_save_path,
            shape=all_embeddings.shape,
            mode="w+",
            dtype=all_embeddings.dtype,
        )
        length = all_embeddings.shape[0]
        # add in batch
        save_batch_size = 10000
        if length > save_batch_size:
            for i in tqdm(
                range(0, length, save_batch_size), leave=False, desc="Saving Embeddings"
            ):
                j = min(i + save_batch_size, length)
                memmap[i:j] = all_embeddings[i:j]
        else:
            memmap[:] = all_embeddings

    def st_encode_all(self):
        if self.gpu_num > 1:
            print("Use multi gpu!")
            self.batch_size = self.batch_size * self.gpu_num

        sentence_list = [item["contents"] for item in self.corpus]
        if self.retrieval_method == "e5":
            sentence_list = [f"passage: {doc}" for doc in sentence_list]
        all_embeddings = self.encoder.encode(sentence_list, batch_size=self.batch_size)

        return all_embeddings

    def encode_all(self):
        if self.gpu_num > 1:
            print("Use multi gpu!")
            self.encoder = torch.nn.DataParallel(self.encoder)
            self.batch_size = self.batch_size * self.gpu_num

        all_embeddings = []

        for start_idx in tqdm(
            range(0, len(self.corpus), self.batch_size), desc="Inference Embeddings:"
        ):
            batch_data = self.corpus[start_idx : start_idx + self.batch_size][
                "contents"
            ]

            if self.retrieval_method == "e5":
                batch_data = [f"passage: {doc}" for doc in batch_data]

            inputs = self.tokenizer(
                batch_data,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=self.max_length,
            ).to("cuda")

            inputs = {k: v.cuda() for k, v in inputs.items()}

            # TODO: support encoder-only T5 model
            if "T5" in type(self.encoder).__name__ or (
                self.gpu_num > 1 and "T5" in type(self.encoder.module).__name__
            ):
                # T5-based retrieval model
                decoder_input_ids = torch.zeros(
                    (inputs["input_ids"].shape[0], 1), dtype=torch.long
                ).to(inputs["input_ids"].device)
                output = self.encoder(
                    **inputs, decoder_input_ids=decoder_input_ids, return_dict=True
                )
                embeddings = output.last_hidden_state[:, 0, :]

            else:
                output = self.encoder(**inputs, return_dict=True)
                embeddings = pooling(
                    output.pooler_output,
                    output.last_hidden_state,
                    inputs["attention_mask"],
                    self.pooling_method,
                )
                if "dpr" not in self.retrieval_method:
                    embeddings = torch.nn.functional.normalize(embeddings, dim=-1)

            embeddings = cast(torch.Tensor, embeddings)
            embeddings = embeddings.detach().cpu().numpy()
            all_embeddings.append(embeddings)

        all_embeddings = np.concatenate(all_embeddings, axis=0)
        all_embeddings = all_embeddings.astype(np.float32)

        return all_embeddings

    @torch.no_grad()
    def build_dense_index(self):
        """Obtain the representation of documents based on the embedding model(BERT-based) and
        construct a faiss index.
        """

        if os.path.exists(self.index_save_path):
            print("The index file already exists and will be overwritten.")

        if self.use_sentence_transformer:
            from flashrag.retriever.encoder import STEncoder

            self.encoder = STEncoder(
                model_name=self.retrieval_method,
                model_path=self.model_path,
                max_length=self.max_length,
                use_fp16=self.use_fp16,
            )
            hidden_size = self.encoder.model.get_sentence_embedding_dimension()
        else:
            self.encoder, self.tokenizer = load_model(
                model_path=self.model_path, use_fp16=self.use_fp16
            )
            hidden_size = self.encoder.config.hidden_size

        if self.embedding_path is not None:
            corpus_size = len(self.corpus)
            all_embeddings = self._load_embedding(
                self.embedding_path, corpus_size, hidden_size
            )
        else:
            all_embeddings = (
                self.st_encode_all()
                if self.use_sentence_transformer
                else self.encode_all()
            )
            if self.save_embedding:
                self._save_embedding(all_embeddings)
            del self.corpus

        # build index
        print("Creating index")
        dim = all_embeddings.shape[-1]
        if self.faiss_type == "IVF" or self.faiss_type == "IndexIVFFlat":
            faiss_index = faiss.index_factory(
                dim, "IVF4096,Flat", faiss.METRIC_INNER_PRODUCT
            )
        elif self.faiss_type == "IndexIVFPQ":
            print("Using IndexIVFPQ")
            quantizer = faiss.IndexFlatL2(dim)
            nlist = 4096  # 聚类中心的数量
            m = 16  # PQ量化中的子空间数量
            nbits = 8  # PQ量化中的每个子空间的码字长度
            faiss_index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits)
        else:
            faiss_index = faiss.index_factory(
                dim, self.faiss_type, faiss.METRIC_INNER_PRODUCT
            )

        if self.faiss_gpu:
            co = faiss.GpuMultipleClonerOptions()
            co.useFloat16 = True
            co.shard = True
            faiss_index = faiss.index_cpu_to_all_gpus(faiss_index, co)
            if not faiss_index.is_trained:
                faiss_index.train(all_embeddings)
            faiss_index.add(all_embeddings)
            faiss_index = faiss.index_gpu_to_cpu(faiss_index)
        else:
            if not faiss_index.is_trained:
                faiss_index.train(all_embeddings)
            faiss_index.add(all_embeddings)  

        faiss.write_index(faiss_index, self.index_save_path)
        print("Finish!")


MODEL2POOLING = {"e5": "mean", "bge": "cls", "contriever": "mean", "jina": "mean"}


def main():
    parser = argparse.ArgumentParser(description="Creating index.")

    # Basic parameters
    parser.add_argument("--retrieval_method", type=str, default="bm25")
    parser.add_argument(
        "--model_path", type=str, default="/root/mount/HF_Models/e5-base-v2"
    )
    parser.add_argument(
        "--corpus_path",
        type=str,
        default="/root/mount/FlashRAG/FlashRAG_datasets/corpus/retrieval-corpus/wiki_dpr_100w/wiki_dump.jsonl",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="/root/mount/FlashRAG/FlashRAG_datasets/corpus/retrieval-corpus/bm25_index",
    )

    # Parameters for building dense index
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--use_fp16", default=False, action="store_true")
    parser.add_argument("--pooling_method", type=str, default="mean")
    parser.add_argument(
        "--faiss_type", type=str, default="IndexIVFPQ"
    )  # Flat IVF PQ HNSW AutoTune IndexBinaryFlat IndexIVFFlat Index2Layer IndexIDMap IndexPreTransform
    parser.add_argument("--embedding_path", type=str, default=None)
    parser.add_argument("--save_embedding", action="store_true", default=False)
    parser.add_argument("--faiss_gpu", default=False, action="store_true")
    parser.add_argument("--sentence_transformer", action="store_true", default=False)
    parser.add_argument(
        "--bm25_backend", default="bm25s", choices=["bm25s", "pyserini"]
    )

    args = parser.parse_args()

    if args.pooling_method is None:
        pooling_method = "mean"
        for k, v in MODEL2POOLING.items():
            if k in args.retrieval_method.lower():
                pooling_method = v
                break
    else:
        if args.pooling_method not in ["mean", "cls", "pooler"]:
            raise NotImplementedError
        else:
            pooling_method = args.pooling_method

    index_builder = Index_Builder(
        retrieval_method=args.retrieval_method,
        model_path=args.model_path,
        corpus_path=args.corpus_path,
        save_dir=args.save_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        use_fp16=args.use_fp16,
        pooling_method=pooling_method,
        faiss_type=args.faiss_type,
        embedding_path=args.embedding_path,
        save_embedding=args.save_embedding,
        faiss_gpu=args.faiss_gpu,
        use_sentence_transformer=args.sentence_transformer,
        bm25_backend=args.bm25_backend,
    )
    index_builder.build_index()


if __name__ == "__main__":

    main()

"""
以下是对您提到的几种Faiss索引方法的解释,以及它们在内存占用和检索精度方面的比较:

1. **IndexFlat**:这是一种基础索引,执行穷举搜索,没有使用任何聚类或量化技术来减少搜索空间。它直接计算查询向量与数据库中所有向量的距离。这种方法简单但效率较低,尤其是在大规模数据集上。

2. **IndexIVF**(Inverted File Indexing):这种方法通过聚类(通常是k-means)来减少需要计算距离的目标向量个数。首先,对所有向量进行聚类,得到固定数目的聚类中心。查询时,先计算查询向量与聚类中心的距离,然后只计算查询向量与最近的几个聚类中心下的向量的距离。这种方法可以显著减少需要比较的向量数量,提高检索速度。

3. **IndexPQ**(Product Quantization):这是一种量化技术,将高维空间划分为多个子空间,并在每个子空间中进行聚类,然后将聚类中心压缩为码本。这种方法可以减少存储需求和计算量,但可能会牺牲一些精度。

4. **IndexHNSW**(Hierarchical Navigable Small World):这是一种基于图的索引结构,通过构建层次化的图来加速最近邻搜索。它在大规模数据集上表现出色,尤其是在高维空间中。

5. **AutoTune**:这是一种自动调优机制,可以根据数据集和查询负载自动选择最佳的索引参数。它可以帮助用户在不同的索引方法之间做出选择,以达到最佳的性能和精度平衡。

6. **IndexBinaryFlat**:这是针对二进制向量的“flat”索引,执行穷举搜索。它将向量存储为字节数组,因此占用的内存较少。适用于维度为8的倍数的向量。

7. **IndexIVFFlat**:这是IndexIVF的变种,使用IndexFlat作为量化器。它结合了IVF的聚类优势和Flat索引的简单性,适用于大规模数据集。

8. **Index2Layer**:这个索引类似于IndexIVFPQ,但不包含倒排列表,代码存储顺序,搜索功能未实现。主要用于存储编码向量,可以随机访问。

9. **IndexIDMap**:这个索引包装了另一个索引,允许带有ID的向量添加。它在底层索引中存储向量,并允许通过ID访问。

10. **IndexPreTransform**:这个索引允许在添加向量到索引之前对数据进行预处理。它可以与VectorTransform一起使用,以透明地应用变换。

在这些方法中,**IndexPQ**和**IndexBinaryFlat**可以占用相对较小的内存,同时保持较好的检索精度。IndexPQ通过量化技术减少存储需求,而IndexBinaryFlat通过将向量存储为字节数组来减少内存占用。这两种方法都在减少内存使用的同时,通过不同的技术保持了检索的准确性。


"""
