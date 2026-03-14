import sys
sys.path.append("/root/mount/ReasoningRAG/APG_RAG")

import re
import math
from typing import List, Dict, Any, Optional
import asyncio
from concurrent.futures import ThreadPoolExecutor

import torch
import numpy as np
import spacy
from dataclasses import dataclass
from tqdm import tqdm
from flashrag.retriever.encoder import Encoder

@dataclass
class Sentence:
    """
    句子数据结构：表示原始句子本身。
    """

    text: str
    index: int  # 在整个句子列表中的全局索引
    title: str  # 该句子所属的文档标题


@dataclass
class SentenceWithContext:
    """
    带上下文的句子，用于动态上下文窗口阶段的中间结果。
    """

    core_sentence: Sentence
    context_sentences: List[Sentence]  # 动态扩展的上下文窗口（按顺序排列）
    context_text: str  # 上下文拼接文本


@dataclass
class EncodedSentence:
    """
    编码后的句子结构，承载两次嵌入以及加权嵌入的结果。
    """

    sentence_with_context: SentenceWithContext
    core_embedding: np.ndarray  # 核心句子嵌入
    context_embedding: Optional[np.ndarray]  # 上下文嵌入（无上下文时为 None）
    weighted_embedding: np.ndarray  # 加权嵌入（用于最终检索）


class SentenceRerankTool_v2:
    """
    句子级别重排序工具类。
    """

    def __init__(self, config, device: str = "cpu", sentence_splitter=None):
        """
        :param config: 配置字典，包含编码器相关配置（retrieval_pooling_method, retrieval_query_max_length, retrieval_use_fp16, instruction）
        :param device: 计算设备，例如 "cpu" 或 "cuda:0"。注意：如果设置了 CUDA_VISIBLE_DEVICES，应使用 "cuda:0"（逻辑GPU）
        :param sentence_splitter: 可选的分句器（SpaCy nlp 对象），如果为 None 则在内部构建一个英文分句器
        """
        self.device = device
        self.sentence_splitter = sentence_splitter or self._build_default_sentence_splitter()
        
        # 创建 Encoder（会自动使用默认CUDA设备，如果设置了CUDA_VISIBLE_DEVICES，会自动使用逻辑GPU 0）
        # flashrag/retriever/utils.py 中的 load_model 使用 model.cuda()，encode 方法中使用 v.cuda()
        # 这些都会使用当前的默认CUDA设备，如果设置了CUDA_VISIBLE_DEVICES，就会使用逻辑GPU 0
        self.encoder = Encoder(
                model_name="e5",
                model_path="/root/mount/Models/e5-base-v2",
                pooling_method=config["retrieval_pooling_method"],
                max_length=config["retrieval_query_max_length"],
                use_fp16=config["retrieval_use_fp16"],
                instruction=config["instruction"],
            )

    @staticmethod
    def _l2_normalize_np(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        """对 numpy 向量做 L2 归一化，避免除零。"""
        norm = np.linalg.norm(vec)
        if norm < eps:
            return vec
        return vec / norm

    @staticmethod
    def _contextual_reconstruct(
        core_emb: np.ndarray,
        context_emb: np.ndarray,
        rho: float,
        eps: float = 1e-8,
    ) -> np.ndarray:
        """
        基于正交残差与语义保真度约束的上下文补全：
        h_weighted = h + beta * r，且 cos(h_weighted, h) >= rho
        """
        h = SentenceRerankTool_v2._l2_normalize_np(core_emb, eps)
        u = SentenceRerankTool_v2._l2_normalize_np(context_emb, eps)

        # 正交残差 r = u - proj_h(u)
        proj = np.dot(u, h) * h  # h 已归一化，此处 h^T h = 1
        r = u - proj
        r_norm = np.linalg.norm(r)
        if r_norm < eps:
            return h

        # beta = ||h|| / ||r|| * sqrt(1/rho^2 - 1)，其中 ||h|| = 1
        beta = math.sqrt(max(1.0 / (rho * rho) - 1.0, 0.0)) / r_norm
        h_weighted = h + beta * r
        return SentenceRerankTool_v2._l2_normalize_np(h_weighted, eps)

    @staticmethod
    def _build_default_sentence_splitter():
        """
        默认的英文分句器实现.
        """
        nlp = spacy.load(
            "en_core_web_sm",
            exclude=["tok2vec", "tagger", "parser", "attribute_ruler", "ner", "lemmatizer"],
        )
        nlp.add_pipe("sentencizer")
        return nlp

    # 老版本
    def sentence_rank_single(
        self,
        query_emb: torch.Tensor,
        retrieval_results: List[Dict[str, Any]],
        sentence_reserve_ratio: float = 0.75,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        单个样本的句子级别重排序。

        :param query_emb: 单个 query 的向量 (dim,) 或 (1, dim)，需在外部按需归一化并放到正确 device 上
        :param retrieval_results: 单个样本的检索结果列表，每个元素为
                                  {"id": <代码索引标识>, "contents": <索引对应的文本内容>}
        :param sentence_reserve_ratio: 句子保留比例
        :return: 排序后的句子级别检索结果列表，[{"contents": ..., "score": ...}, ...]
        """
        if not retrieval_results:
            return []

        # 1. 按照检索结果收集 title 和 body，并整合成总的文本块
        # contents 默认格式与原实现一致：第一行是 title，其余是 body
        title_body_dict: Dict[str, str] = {}
        for item in retrieval_results:
            contents = item.get("contents", "")
            splited_contents = re.split(r"\n", contents, maxsplit=1)
            title = splited_contents[0].strip()
            body = splited_contents[1].strip() if len(splited_contents) > 1 else ""

            if title not in title_body_dict:
                title_body_dict[title] = body
            else:
                # 多个相同 title 的文档，使用换行分隔
                title_body_dict[title] = title_body_dict[title] + "\n" + body

        # 2. 分割文本块为句子，并整理为 sentence_list + sentence_stats_list
        sentence_list: List[str] = []
        sentence_stats_list: List[List[Any]] = []
        sentences_neat_list: List[str] = []

        for title, body in title_body_dict.items():
            sentences_doc = list(self.sentence_splitter(body).sents)
            sentences_w_title = [title + ": " + sent.text for sent in sentences_doc]
            sentences_neat = [sent.text for sent in sentences_doc]

            stats = [[title, 0] for _ in range(len(sentences_w_title))]
            sentence_list.extend(sentences_w_title)
            sentence_stats_list.extend(stats)
            sentences_neat_list.extend(sentences_neat)

        # 3. 句子编码
        if len(sentence_list) == 0:
            return []

        sentence_embs_np = self.encoder.encode(sentence_list)
        sentence_embs = torch.from_numpy(np.array(sentence_embs_np)).to(self.device)

        # 4. 决定需要保留的句子个数（向下取整，最少保留 1 个）
        sentence_reserve_num = int(len(sentence_list) * sentence_reserve_ratio)
        sentence_reserve_num = len(sentence_list) if sentence_reserve_num == 0 else sentence_reserve_num

        # 5. 计算余弦相似度并排序
        if query_emb.dim() == 1:
            query_vec = query_emb.unsqueeze(0)
        else:
            query_vec = query_emb

        similarities = torch.matmul(query_vec, sentence_embs.T).squeeze()
        topk_values, nearest_embs_idxs = torch.topk(
            similarities, sentence_reserve_num, dim=-1, largest=True, sorted=True
        )
        cos_k2_idxs = nearest_embs_idxs.squeeze().cpu().numpy()
        cos_scores = topk_values.squeeze().cpu().numpy()

        # 保证类型可被 zip 迭代
        if not isinstance(cos_k2_idxs, list):
            cos_k2_idxs = cos_k2_idxs.tolist()
        if not isinstance(cos_scores, list):
            cos_scores = cos_scores.tolist()

        # 6. 按照 cos_k2_idxs 修改引用状态，不为 0 表示被引用
        for idx, score in zip(cos_k2_idxs, cos_scores):
            score_value = score.item() if isinstance(score, torch.Tensor) else float(score)
            sentence_stats_list[idx][1] = score_value

        # 7. 顺序遍历句子，根据引用状态整理检索结果
        retrieval_results_sent_level: List[Dict[str, Any]] = []
        current_title = None
        current_content = ""
        retrival_result_score: List[float] = []

        for idx, (title, ref_status) in enumerate(sentence_stats_list):
            if ref_status != 0:
                if title != current_title:
                    if current_content:
                        avg_score = sum(retrival_result_score) / len(retrival_result_score)
                        retrieval_results_sent_level.append(
                            {"contents": current_content, "score": avg_score}
                        )
                        retrival_result_score.clear()

                    current_title = title
                    current_content = f"(Title: {title}): {sentences_neat_list[idx]}"
                    retrival_result_score.append(ref_status)
                else:
                    current_content += "\n" + sentences_neat_list[idx]
                    retrival_result_score.append(ref_status)

        if current_content:
            avg_score = sum(retrival_result_score) / len(retrival_result_score)
            retrieval_results_sent_level.append(
                {"contents": current_content, "score": avg_score}
            )

        # 8. 将 retrieval_results 按照 score 排序
        retrieval_results_sent_level = sorted(
            retrieval_results_sent_level, key=lambda x: x["score"], reverse=True
        )

        return retrieval_results_sent_level

    # 老版本
    def sentence_rank(
        self,
        query_batch_emb: torch.Tensor,
        batch_retrieval_results: List[List[Dict[str, Any]]],
        sentence_reserve_ratio: float = 0.75,
        **kwargs,
    ) -> List[List[Dict[str, Any]]]:
        """
        批处理版本的句子级别重排序，内部调用单样本版本 `sentence_rank_single`。

        :param query_batch_emb: (batch, dim) 的查询向量，需在外部按需归一化
        :param batch_retrieval_results: 批量检索结果，
               形如 [[{"id": ..., "contents": ...}, ...],  # 对应第一个 query
                     [{"id": ..., "contents": ...}, ...],  # 对应第二个 query
                     ...]
        :param sentence_reserve_ratio: 句子保留比例
        :return: 批量的句子级别检索结果
        """
        query_batch_emb = query_batch_emb.to(self.device)

        batch_results: List[List[Dict[str, Any]]] = []
        for query_emb, retrieval_results in zip(query_batch_emb, batch_retrieval_results):
            single_result = self.sentence_rank_single(
                query_emb=query_emb,
                retrieval_results=retrieval_results,
                sentence_reserve_ratio=sentence_reserve_ratio,
                **kwargs,
            )
            batch_results.append(single_result)

        torch.cuda.empty_cache()
        return batch_results

    # ======================== Plus 版本：动态上下文 + 加权嵌入 ======================== #

    def _count_words(self, text: str) -> int:
        """统计文本字数（按空格拆分，适配英文场景）"""
        return len(text.split())

    # 同步的单个批处理
    def sentence_rank_plus_single(
        self,
        query_emb: torch.Tensor,
        retrieval_results: List[Dict[str, Any]],
        sentence_reserve_ratio: float = 0.7,
        rho: float = 0.98,
        max_context_words: int = 100,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        单个样本的句子级别重排序（Plus 版本）：
        - 第一次嵌入：对所有原始句子编码，用于计算与 query 的相似度
        - 动态上下文扩展：基于 query 相似度和 max_context_words 构建每个句子的上下文窗口
        - 第二次嵌入：对核心句子和上下文分别编码，正交补全并依据语义保真度 rho 生成加权嵌入
        - 使用加权嵌入与 query_emb 计算相似度并排序
        """
        if not retrieval_results:
            return []

        # 1. 先按 id 对检索结果排序，再按 title 收集 body，并整合成总的文本块
        #    这里将相同 title 的多个检索结果的 body 先拼接成一个长文本，
        #    再做一次统一分句，从而保证：
        #    **同一个 title 下的所有句子在 sentences 列表中是连续出现的**。
        #    额外约定：
        #    - 在同一个 title 下，如果相邻两个检索块的 id 是连续的（形如 n 与 n+1），
        #      则认为它们在原始文档中是完全顺序连接的，此时直接拼接 body，不额外插入换行；
        #    - 如果 id 不连续，则在已有 body 后插入换行再拼接（保持块间分隔）。

        def _safe_id_to_int(v: Any) -> Optional[int]:
            if isinstance(v, int):
                return v
            if isinstance(v, str) and v.isdigit():
                return int(v)
            return None

        retrieval_results_sorted = sorted(
            retrieval_results,
            key=lambda x: (
                _safe_id_to_int(x.get("id")),
                x.get("id"),
            ),
        )

        title_body_dict: Dict[str, str] = {}
        title_last_id_dict: Dict[str, Any] = {}

        for item in retrieval_results_sorted:
            contents = item.get("contents", "")
            splited_contents = re.split(r"\n", contents, maxsplit=1)
            title = splited_contents[0].strip()
            body = splited_contents[1].strip() if len(splited_contents) > 1 else ""

            cur_id_raw = item.get("id")
            cur_id_int = _safe_id_to_int(cur_id_raw)

            if title not in title_body_dict:
                # 第一次出现该 title，直接记录
                title_body_dict[title] = body
            else:
                # 后续同一 title：根据 id 是否连续决定是否插入换行
                last_id_raw = title_last_id_dict.get(title)
                last_id_int = _safe_id_to_int(last_id_raw)

                if (
                    cur_id_int is not None
                    and last_id_int is not None
                    and cur_id_int == last_id_int + 1
                ):
                    # id 连续，认为是原文完全顺接，直接拼接
                    title_body_dict[title] = title_body_dict[title] + body
                else:
                    # id 不连续，用换行隔开不同块
                    title_body_dict[title] = title_body_dict[title] + "..." + "\n" + body

            title_last_id_dict[title] = cur_id_raw

        # 2. 分割文本块为句子，构建 Sentence 列表
        #    由于原始文本块只按单词数量进行了粗粒度分块，这里直接按句号再次分句会产生
        #    一些非常短的“碎片句子”（如只包含 1~3 个单词），这类句子在检索和重排序中
        #    贡献很小，直接丢弃以减少噪声。
        sentences: List[Sentence] = []
        for title, body in title_body_dict.items():
            sentences_doc = list(self.sentence_splitter(body).sents)
            for sent in sentences_doc:
                # 过滤掉单词数少于等于 3 的碎片句子
                if self._count_words(sent.text) <= 3:
                    continue
                sentences.append(
                    Sentence(text=sent.text, index=len(sentences), title=title)
                )

        if not sentences:
            return []

        # 3. 第一次嵌入：编码所有原始句子
        sentence_texts = [s.text for s in sentences]
        sentence_embs_np = self.encoder.encode(sentence_texts)
        sentence_embs = torch.from_numpy(np.array(sentence_embs_np)).to(self.device)

        # query_emb 归一化和维度处理交给外部，这里只做形状适配
        if query_emb.dim() == 1:
            query_vec = query_emb.unsqueeze(0)
        else:
            query_vec = query_emb

        # 4. 计算每个句子与查询的相似度
        similarities = torch.matmul(query_vec, sentence_embs.T).squeeze()
        if similarities.dim() == 0:
            similarities = similarities.unsqueeze(0)

        similarities_np = similarities.detach().cpu().numpy().tolist()

        # 5. 为每个句子构建动态上下文窗口，并生成 SentenceWithContext
        #    要求：
        #    - 上下文只允许来自「同一个 title」的句子；
        #    - 在 sentences 列表中，遇到 title 变化的位置视为“上下文边界”，
        #      不能跨越该边界继续向前/向后扩展；
        #    - 在不越界的前提下，从左右两侧中选择与 query 相似度更高的一侧扩展，
        #      直到字数达到 max_context_words 或两侧都到达边界。
        n = len(sentences)
        sentences_with_context: List[SentenceWithContext] = []

        for center_idx, core_sentence in enumerate(sentences):
            context_indices: List[int] = []
            context_length = 0

            sims = similarities_np[:]
            sims[center_idx] = float("-inf")  # 避免选择自身

            left = center_idx - 1
            right = center_idx + 1
            core_title = core_sentence.title

            # 标记左右两侧是否已经到达“上下文边界”（title 改变或越界）
            left_blocked = False
            right_blocked = False

            while context_length < max_context_words:
                # 计算左侧候选相似度：只在未越界、未被标记为 blocked、
                # 且 title 与当前句子一致时才允许参与竞争
                if not left_blocked and left >= 0:
                    if sentences[left].title == core_title:
                        left_sim = sims[left]
                    else:
                        # 一旦发现 title 不同，则该方向到达“上下文边界”，之后不再尝试向该方向扩展
                        left_sim = float("-inf")
                        left_blocked = True
                else:
                    left_sim = float("-inf")

                # 右侧逻辑同上
                if not right_blocked and right < n:
                    if sentences[right].title == core_title:
                        right_sim = sims[right]
                    else:
                        right_sim = float("-inf")
                        right_blocked = True
                else:
                    right_sim = float("-inf")

                if left_sim == float("-inf") and right_sim == float("-inf"):
                    break

                # 在仍然可用的左右候选中选择相似度更高的一侧
                if left_sim >= right_sim:
                    idx = left
                    left -= 1
                else:
                    idx = right
                    right += 1

                if idx < 0 or idx >= n or sims[idx] == float("-inf"):
                    continue

                sent_text = sentences[idx].text
                words = self._count_words(sent_text)
                if context_length + words <= max_context_words:
                    context_indices.append(idx)
                    context_length += words
                    sims[idx] = float("-inf")
                else:
                    break

            context_sentences = [sentences[i] for i in context_indices]
            context_text = " ".join(s.text for s in context_sentences) if context_sentences else ""

            sentences_with_context.append(
                SentenceWithContext(
                    core_sentence=core_sentence,
                    context_sentences=context_sentences,
                    context_text=context_text,
                )
            )

        # 6. 第二次嵌入：核心句子和上下文，得到 EncodedSentence
        encoded_sentences: List[EncodedSentence] = []
        for swc in sentences_with_context:
            h_core = self._l2_normalize_np(self.encoder.encode([swc.core_sentence.text])[0])
            if not swc.context_text.strip():
                h_context = None
                h_weighted = h_core
            else:
                h_context = self._l2_normalize_np(self.encoder.encode([swc.context_text])[0])
                h_weighted = self._contextual_reconstruct(
                    core_emb=h_core,
                    context_emb=h_context,
                    rho=rho,
                )

            encoded_sentences.append(
                EncodedSentence(
                    sentence_with_context=swc,
                    core_embedding=h_core,
                    context_embedding=h_context,
                    weighted_embedding=h_weighted,
                )
            )

        # 7. 使用加权嵌入与 query_emb 计算相似度并排序
        # 将 query_vec 转为 numpy，用点积计算相似度
        query_vec_np = query_vec.detach().cpu().numpy().reshape(-1)
        sims_weighted: List[float] = []
        for enc in encoded_sentences:
            sim = float(np.dot(enc.weighted_embedding, query_vec_np))
            sims_weighted.append(sim)

        # 根据相似度选出前若干句子，得到“保留句子集合”
        num_sent = len(encoded_sentences)
        sentence_reserve_num = int(num_sent * sentence_reserve_ratio)
        sentence_reserve_num = num_sent if sentence_reserve_num == 0 else sentence_reserve_num

        top_indices = np.argsort(sims_weighted)[::-1][:sentence_reserve_num].tolist()
        kept_idx_set = set(top_indices)

        # 8. 将保留的句子按照原始顺序与 title 重新整理为段落级别结果：
        #    - 一开始 sentences 就是按 title 分组后、在每个 title 内按原始顺序展开的；
        #    - 这里先用加权相似度做一次句子级过滤（kept_idx_set）；
        #    - 再按原始顺序扫描，遇到同一 title 的连续句子就拼成一个完整文本块。
        retrieval_results_sent_level_filtered: List[Dict[str, Any]] = []
        current_title: Optional[str] = None
        current_content = ""
        retrival_result_score: List[float] = []

        for idx, enc in enumerate(encoded_sentences):
            if idx not in kept_idx_set:
                continue

            title = enc.sentence_with_context.core_sentence.title
            sentence_text = enc.sentence_with_context.core_sentence.text
            score = sims_weighted[idx]

            if title != current_title:
                # 遇到新的 title，先把上一个 title 的块收尾
                if current_content:
                    avg_score = sum(retrival_result_score) / len(retrival_result_score)
                    retrieval_results_sent_level_filtered.append(
                        {"contents": current_content, "sentence_avg_score": avg_score}
                    )
                    retrival_result_score.clear()

                current_title = title
                current_content = f"(Title: {title}): {sentence_text}"
                retrival_result_score.append(float(score))
            else:
                # 同一 title 下的句子按原始顺序追加
                current_content += "\n" + sentence_text
                retrival_result_score.append(float(score))

        if current_content:
            avg_score = sum(retrival_result_score) / len(retrival_result_score)
            retrieval_results_sent_level_filtered.append(
                {"contents": current_content, "sentence_avg_score": avg_score}
            )

        # 最终按段落平均得分排序
        retrieval_results_sent_level_filtered = sorted(
            retrieval_results_sent_level_filtered, key=lambda x: x["sentence_avg_score"], reverse=True
        )

        return retrieval_results_sent_level_filtered

    # 虚假的批处理版本：线性循环的逐个批处理
    def sentence_rank_plus(
        self,
        query_batch_emb: torch.Tensor,
        batch_retrieval_results: List[List[Dict[str, Any]]],
        sentence_reserve_ratio: float = 0.75,
        rho: float = 0.98,
        max_context_words: int = 100,
        **kwargs,
    ) -> List[List[Dict[str, Any]]]:
        """
        连续批处理版本的句子级别重排序（Plus 版本），内部调用 `sentence_rank_plus_single`：
        - 动态上下文扩展
        - 核心句子 + 上下文的加权嵌入
        """
        query_batch_emb = query_batch_emb.to(self.device)

        batch_size = len(batch_retrieval_results)
        batch_results: List[List[Dict[str, Any]]] = []
        
        # 使用 tqdm 显示进度条
        with tqdm(
            total=batch_size,
            desc="句子重排序",
            unit="样本",
            ncols=100,
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
        ) as pbar:
            for query_emb, retrieval_results in zip(query_batch_emb, batch_retrieval_results):
                single_result = self.sentence_rank_plus_single(
                    query_emb=query_emb,
                    retrieval_results=retrieval_results,
                    sentence_reserve_ratio=sentence_reserve_ratio,
                    rho=rho,
                    max_context_words=max_context_words,
                    **kwargs,
                )
                batch_results.append(single_result)
                pbar.update(1)

        torch.cuda.empty_cache()
        return batch_results

    # 真正的批处理版本：优化嵌入和并行处理
    def sentence_rank_plus_batch(
        self,
        query_batch_emb: torch.Tensor,
        batch_retrieval_results: List[List[Dict[str, Any]]],
        sentence_reserve_ratio: float = 0.7,
        rho: float = 0.98,
        max_context_words: int = 100,
        max_workers: int = 4,
        show_progress: bool = False,
        **kwargs,
    ) -> List[List[Dict[str, Any]]]:
        """
        真正的批处理版本的句子级别重排序（Plus 版本），优化点：
        1. 批处理嵌入：第一次和第二次嵌入都使用批处理
        2. 并行处理：使用协程和线程池并行处理文本切分、上下文构建等CPU密集型任务
        3. 按主题/句子切分：支持批量处理多个样本
        
        :param query_batch_emb: (batch, dim) 的查询向量，需在外部按需归一化
        :param batch_retrieval_results: 批量检索结果
        :param sentence_reserve_ratio: 句子保留比例
        :param rho: 语义保真度阈值（越接近 1 越保守）
        :param max_context_words: 上下文窗口的最大字数
        :param max_workers: 并行处理的线程数
        :param show_progress: 是否显示内部进度条，默认 False
        :return: 批量的句子级别检索结果
        """
        query_batch_emb = query_batch_emb.to(self.device)
        batch_size = len(batch_retrieval_results)
        
        if batch_size == 0:
            return []
        
        # 1. 并行处理每个样本的文本切分和句子构建（CPU密集型）
        def process_single_sample_text(retrieval_results: List[Dict[str, Any]]) -> tuple:
            """处理单个样本的文本切分，返回 (sentences, title_body_dict)"""
            if not retrieval_results:
                return [], {}
            
            def _safe_id_to_int(v: Any) -> Optional[int]:
                if isinstance(v, int):
                    return v
                if isinstance(v, str) and v.isdigit():
                    return int(v)
                return None
            
            retrieval_results_sorted = sorted(
                retrieval_results,
                key=lambda x: (
                    _safe_id_to_int(x.get("id")),
                    x.get("id"),
                ),
            )
            
            title_body_dict: Dict[str, str] = {}
            title_last_id_dict: Dict[str, Any] = {}
            
            for item in retrieval_results_sorted:
                # 同时检查contents和content字段
                contents = item.get("contents", item.get("content", ""))
                splited_contents = re.split(r"\n", contents, maxsplit=1)
                title = splited_contents[0].strip()
                body = splited_contents[1].strip() if len(splited_contents) > 1 else ""
                
                cur_id_raw = item.get("id")
                cur_id_int = _safe_id_to_int(cur_id_raw)
                
                if title not in title_body_dict:
                    title_body_dict[title] = body
                else:
                    last_id_raw = title_last_id_dict.get(title)
                    last_id_int = _safe_id_to_int(last_id_raw)
                    
                    if (
                        cur_id_int is not None
                        and last_id_int is not None
                        and cur_id_int == last_id_int + 1
                    ):
                        title_body_dict[title] = title_body_dict[title] + body
                    else:
                        title_body_dict[title] = title_body_dict[title] + "..." + "\n" + body
                
                title_last_id_dict[title] = cur_id_raw
            
            sentences: List[Sentence] = []
            for title, body in title_body_dict.items():
                sentences_doc = list(self.sentence_splitter(body).sents)
                for sent in sentences_doc:
                    if self._count_words(sent.text) <= 3:
                        continue
                    sentences.append(
                        Sentence(text=sent.text, index=len(sentences), title=title)
                    )
            
            return sentences, title_body_dict
        
        # 使用线程池并行处理文本切分
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            mapped_results = executor.map(process_single_sample_text, batch_retrieval_results)
            if show_progress:
                text_processing_results = list(
                    tqdm(
                        mapped_results,
                        total=batch_size,
                        desc="文本切分",
                        unit="样本",
                    )
                )
            else:
                text_processing_results = list(mapped_results)
        
        batch_sentences: List[List[Sentence]] = []
        batch_title_body_dicts: List[Dict[str, str]] = []
        for sentences, title_body_dict in text_processing_results:
            batch_sentences.append(sentences)
            batch_title_body_dicts.append(title_body_dict)
        
        # 2. 批处理第一次嵌入：所有样本的所有句子一起编码
        all_sentence_texts: List[str] = []
        sentence_boundaries: List[int] = [0]  # 记录每个样本的句子边界
        valid_sample_indices: List[int] = []  # 记录有效样本的索引（排除空句子列表的样本）
        
        for idx, sentences in enumerate(batch_sentences):
            if sentences:
                all_sentence_texts.extend([s.text for s in sentences])
                sentence_boundaries.append(len(all_sentence_texts))
                valid_sample_indices.append(idx)
            else:
                sentence_boundaries.append(sentence_boundaries[-1])
        
        if not all_sentence_texts:
            return [[] for _ in range(batch_size)]
        
        # 批处理编码所有句子
        all_sentence_embs_np = self.encoder.encode(all_sentence_texts)
        all_sentence_embs = torch.from_numpy(np.array(all_sentence_embs_np)).to(self.device)
        
        # 3. 批处理计算相似度并构建上下文
        def build_context_for_sample(
            sample_idx: int,
            sentences: List[Sentence],
            sentence_embs: torch.Tensor,
            query_emb: torch.Tensor,
        ) -> List[SentenceWithContext]:
            """为单个样本构建上下文窗口"""
            if not sentences:
                return []
            
            # 计算相似度
            if query_emb.dim() == 1:
                query_vec = query_emb.unsqueeze(0)
            else:
                query_vec = query_emb
            
            similarities = torch.matmul(query_vec, sentence_embs.T).squeeze()
            if similarities.dim() == 0:
                similarities = similarities.unsqueeze(0)
            
            similarities_np = similarities.detach().cpu().numpy().tolist()
            
            # 构建上下文窗口
            n = len(sentences)
            sentences_with_context: List[SentenceWithContext] = []
            
            for center_idx, core_sentence in enumerate(sentences):
                context_indices: List[int] = []
                context_length = 0
                
                sims = similarities_np[:]
                sims[center_idx] = float("-inf")
                
                left = center_idx - 1
                right = center_idx + 1
                core_title = core_sentence.title
                
                left_blocked = False
                right_blocked = False
                
                while context_length < max_context_words:
                    if not left_blocked and left >= 0:
                        if sentences[left].title == core_title:
                            left_sim = sims[left]
                        else:
                            left_sim = float("-inf")
                            left_blocked = True
                    else:
                        left_sim = float("-inf")
                    
                    if not right_blocked and right < n:
                        if sentences[right].title == core_title:
                            right_sim = sims[right]
                        else:
                            right_sim = float("-inf")
                            right_blocked = True
                    else:
                        right_sim = float("-inf")
                    
                    if left_sim == float("-inf") and right_sim == float("-inf"):
                        break
                    
                    if left_sim >= right_sim:
                        idx = left
                        left -= 1
                    else:
                        idx = right
                        right += 1
                    
                    if idx < 0 or idx >= n or sims[idx] == float("-inf"):
                        continue
                    
                    sent_text = sentences[idx].text
                    words = self._count_words(sent_text)
                    if context_length + words <= max_context_words:
                        context_indices.append(idx)
                        context_length += words
                        sims[idx] = float("-inf")
                    else:
                        break
                
                context_sentences = [sentences[i] for i in context_indices]
                context_text = " ".join(s.text for s in context_sentences) if context_sentences else ""
                
                sentences_with_context.append(
                    SentenceWithContext(
                        core_sentence=core_sentence,
                        context_sentences=context_sentences,
                        context_text=context_text,
                    )
                )
            
            return sentences_with_context
        
        # 并行构建上下文窗口
        batch_sentences_with_context: List[List[SentenceWithContext]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            context_tasks = []
            for valid_idx, sample_idx in enumerate(valid_sample_indices):
                start_idx = sentence_boundaries[sample_idx]
                end_idx = sentence_boundaries[sample_idx + 1]
                sample_sentence_embs = all_sentence_embs[start_idx:end_idx]
                sample_sentences = batch_sentences[sample_idx]
                sample_query_emb = query_batch_emb[sample_idx]
                
                task = executor.submit(
                    build_context_for_sample,
                    sample_idx,
                    sample_sentences,
                    sample_sentence_embs,
                    sample_query_emb,
                )
                context_tasks.append((sample_idx, task))
            
            # 收集结果
            context_results = {}
            if show_progress:
                context_tasks_iter = tqdm(context_tasks, desc="构建上下文", unit="样本")
            else:
                context_tasks_iter = context_tasks
            for sample_idx, task in context_tasks_iter:
                context_results[sample_idx] = task.result()
        
        # 填充空样本的结果
        for idx in range(batch_size):
            if idx not in context_results:
                context_results[idx] = []
            batch_sentences_with_context.append(context_results[idx])
        
        # 4. 批处理第二次嵌入：核心句子和上下文一起编码
        all_core_texts: List[str] = []
        all_context_texts: List[str] = []
        context_text_to_idx: Dict[str, int] = {}  # 用于去重上下文文本
        context_idx_mapping: List[Optional[int]] = []  # 记录每个核心句子对应的上下文索引
        
        for sample_idx, sentences_with_context in enumerate(batch_sentences_with_context):
            for swc in sentences_with_context:
                all_core_texts.append(swc.core_sentence.text)
                
                if swc.context_text.strip():
                    # 如果上下文文本已存在，复用索引；否则添加新的
                    if swc.context_text in context_text_to_idx:
                        context_idx_mapping.append(context_text_to_idx[swc.context_text])
                    else:
                        context_idx = len(all_context_texts)
                        all_context_texts.append(swc.context_text)
                        context_text_to_idx[swc.context_text] = context_idx
                        context_idx_mapping.append(context_idx)
                else:
                    context_idx_mapping.append(None)
        
        # 批处理编码核心句子
        if all_core_texts:
            all_core_embs_np = self.encoder.encode(all_core_texts)
            all_core_embs = np.array(all_core_embs_np)
        else:
            all_core_embs = np.array([])
        
        # 批处理编码上下文（已去重）
        if all_context_texts:
            all_context_embs_np = self.encoder.encode(all_context_texts)
            all_context_embs = np.array(all_context_embs_np)
        else:
            all_context_embs = np.array([])
        
        # 构建 EncodedSentence 列表
        batch_encoded_sentences: List[List[EncodedSentence]] = [[] for _ in range(batch_size)]
        core_idx = 0
        
        for sample_idx, sentences_with_context in enumerate(batch_sentences_with_context):
            for swc in sentences_with_context:
                h_core = self._l2_normalize_np(all_core_embs[core_idx])
                context_idx = context_idx_mapping[core_idx]
                core_idx += 1
                
                if context_idx is not None:
                    h_context = self._l2_normalize_np(all_context_embs[context_idx])
                    h_weighted = self._contextual_reconstruct(
                        core_emb=h_core,
                        context_emb=h_context,
                        rho=rho,
                    )
                else:
                    h_context = None
                    h_weighted = h_core
                
                batch_encoded_sentences[sample_idx].append(
                    EncodedSentence(
                        sentence_with_context=swc,
                        core_embedding=h_core,
                        context_embedding=h_context,
                        weighted_embedding=h_weighted,
                    )
                )
        
        # 5. 批处理计算加权相似度并整理结果
        def process_final_results(
            sample_idx: int,
            encoded_sentences: List[EncodedSentence],
            query_emb: torch.Tensor,
        ) -> List[Dict[str, Any]]:
            """处理最终结果：计算相似度、排序、整理"""
            if not encoded_sentences:
                return []
            
            # 计算加权相似度
            query_vec_np = query_emb.detach().cpu().numpy().reshape(-1)
            sims_weighted: List[float] = []
            for enc in encoded_sentences:
                sim = float(np.dot(enc.weighted_embedding, query_vec_np))
                sims_weighted.append(sim)
            
            # 选择保留的句子
            num_sent = len(encoded_sentences)
            sentence_reserve_num = int(num_sent * sentence_reserve_ratio)
            sentence_reserve_num = num_sent if sentence_reserve_num == 0 else sentence_reserve_num
            
            top_indices = np.argsort(sims_weighted)[::-1][:sentence_reserve_num].tolist()
            kept_idx_set = set(top_indices)
            
            # 整理为段落级别结果
            retrieval_results_sent_level_filtered: List[Dict[str, Any]] = []
            current_title: Optional[str] = None
            current_content = ""
            retrival_result_score: List[float] = []
            
            for idx, enc in enumerate(encoded_sentences):
                if idx not in kept_idx_set:
                    continue
                
                title = enc.sentence_with_context.core_sentence.title
                sentence_text = enc.sentence_with_context.core_sentence.text
                score = sims_weighted[idx]
                
                if title != current_title:
                    if current_content:
                        avg_score = sum(retrival_result_score) / len(retrival_result_score)
                        retrieval_results_sent_level_filtered.append(
                            {"contents": current_content, "sentence_avg_score": avg_score}
                        )
                        retrival_result_score.clear()
                    
                    current_title = title
                    current_content = f"(Title: {title}): {sentence_text}"
                    retrival_result_score.append(float(score))
                else:
                    current_content += "\n" + sentence_text
                    retrival_result_score.append(float(score))
            
            if current_content:
                avg_score = sum(retrival_result_score) / len(retrival_result_score)
                retrieval_results_sent_level_filtered.append(
                    {"contents": current_content, "sentence_avg_score": avg_score}
                )
            
            # 按段落平均得分排序
            retrieval_results_sent_level_filtered = sorted(
                retrieval_results_sent_level_filtered, key=lambda x: x["sentence_avg_score"], reverse=True
            )
            
            return retrieval_results_sent_level_filtered
        
        # 并行处理最终结果
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            final_tasks = []
            for sample_idx in range(batch_size):
                task = executor.submit(
                    process_final_results,
                    sample_idx,
                    batch_encoded_sentences[sample_idx],
                    query_batch_emb[sample_idx],
                )
                final_tasks.append(task)
            
            batch_results = []
            if show_progress:
                final_tasks_iter = tqdm(final_tasks, desc="整理结果", unit="样本", total=batch_size)
            else:
                final_tasks_iter = final_tasks
            for task in final_tasks_iter:
                batch_results.append(task.result())
        
        torch.cuda.empty_cache()
        return batch_results

    # ======================== 封装函数：完整的句子过滤流程 ======================== #

    def filter_retrieval_results(
        self,
        question: str,
        retrieval_results: List[Dict[str, Any]],
        config: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """
        完整的句子过滤流程封装函数，包含：
        1. 编码 query 并归一化
        2. 调用 sentence_rank_plus_single 进行句子级别重排序
        3. 格式化输出结果，确保包含 'contents' 和 'id' 字段

        :param question: 查询问题文本
        :param retrieval_results: 检索结果列表，每个元素为 {"id": ..., "contents": ...}
        :param config: 配置字典，包含以下键（可选，有默认值）：
            - sentence_reserve_ratio: 句子保留比例，默认 0.7
            - sentence_rank_rho: 语义保真度阈值，默认 0.98（向1靠拢越保守）
            - sentence_rank_max_context_words: 上下文窗口的最大字数，默认 100
        :return: 过滤后的检索结果列表，每个元素包含 'contents' 和 'id' 字段
        """
        if not retrieval_results:
            return []

        # 1. 编码 query，得到 query_emb（归一化后传入工具）
        query_emb_np = self.encoder.encode([question])
        # encoder.encode 返回 np.ndarray 或 list[np.ndarray]，统一成 numpy 向量
        if isinstance(query_emb_np, (list, tuple)):
            query_vec_np = np.array(query_emb_np[0])
        else:
            query_vec_np = np.array(query_emb_np)[0]

        query_emb = torch.from_numpy(query_vec_np).to(self.device)
        norm = query_emb.norm(dim=-1, keepdim=True)
        if torch.any(norm > 0):
            query_emb = query_emb / norm

        # 2. 从 config 获取参数（带默认值）
        sentence_reserve_ratio = config.get("sentence_reserve_ratio", 0.7)
        fidelity_rho = config.get(
            "sentence_rank_rho",
            config.get("sentence_rank_alpha", 0.98),  # 兼容旧配置
        )
        max_context_words = config.get("sentence_rank_max_context_words", 100)

        # 3. 调用 sentence_rank_plus_single 进行 plus 版本的句子级别重排序
        ranked_results = self.sentence_rank_plus_single(
            query_emb=query_emb,
            retrieval_results=retrieval_results,
            sentence_reserve_ratio=sentence_reserve_ratio,
            rho=fidelity_rho,
            max_context_words=max_context_words,
        )

        # 4. 对输出格式进行兼容处理：
        #    - 确保存在 'contents' 键（sentence_rank_plus_single 已保证）
        #    - 如果缺少 'id'，则使用当前顺序索引作为 id
        filtered_results = []
        for idx, doc in enumerate(ranked_results, start=1):
            if not isinstance(doc, dict):
                # 兜底保护，兼容非 dict 情况
                filtered_results.append({"id": idx, "contents": str(doc)})
                continue
            new_doc = dict(doc)
            if "id" not in new_doc:
                new_doc["id"] = idx
            # sentence_rank_plus_single 输出中 key 为 'contents'，这里保持一致即可
            if "contents" not in new_doc:
                # 若极端情况下不存在 contents，则尝试回退到原始检索内容
                orig_contents = doc.get("content", "")
                new_doc["contents"] = str(orig_contents)
            filtered_results.append(new_doc)

        return filtered_results


if __name__ == "__main__":
    """
    简单的本地测试示例：
    - 使用 e5 编码器构造 query 向量；
    - 使用上面给出的 `retrieval_result` 构造伪造检索结果；
    - 分别调用 `sentence_rank_single` 与 `sentence_rank_plus_single` 做一次前向测试。
    """
    retrieval_result = [
        {
          "id": "4324756",
          "contents": "\"Shortwave radio\"\nsimplest type and the most commonly used for shortwave broadcasting. The instantaneous amplitude of the carrier is controlled by the amplitude of the signal (speech, or music, for example). At the receiver, a simple detector recovers the desired modulation signal from the carrier. Single sideband transmission is a form of amplitude modulation but in effect filters the result of modulation. An amplitude-modulated signal has frequency components both above and below the carrier frequency. If one set of these components is eliminated as well as the residual carrier, only the remaining set is transmitted. This reduces power in the transmission, as"
        },
        {
          "id": "4324758",
          "contents": "\"Shortwave radio\"\nand amateur radio operators. Lower sideband (LSB) is customarilly used below 9 MHz and USB (upper sideband) above 9 MHz. Vestigal sideband transmits the carrier and one complete sideband, but filters out the other sideband. It is a compromise between AM and SSB, enabing simple receivers to be used, but requires almost as much transmitter power as AM. One advantage is only half the bandwidth of an AM signal is used. It can be heard in the transmission of certain radio time signal stations. Vestigial sideband is used for over the air Television Broadcasts both analog and digital. Narrow-band frequency"
        },
        {
          "id": "4324759",
          "contents": "\"Shortwave radio\"\nmodulation (NBFM or NFM) is used typically above 20 MHz. Because of the larger bandwidth required, NBFM is commonly used for VHF communication. Regulations limit the bandwidth of a signal transmitted in the HF bands, and the advantages of frequency modulation are greatest if the FM signal has a wide bandwidth. NBFM is limited to short-range transmissions due to the multiphasic distortions created by the ionosphere. Digital Radio Mondiale (DRM) is a digital modulation for use on bands below 30 MHz. It is a digital signal, like the data modes, below, but is for transmitting audio, like the analog modes"
        },
        {
          "id": "4324760",
          "contents": "\"Shortwave radio\"\nabove. Continuous wave (CW) is on-and-off keying of a carrier, used for Morse code communications and Hellschreiber facsimile-based teleprinter transmissions. It is a data mode, although often listed separately. Radioteletype, fax, digital, slow-scan television, and other systems use forms of frequency-shift keying or audio subcarriers on a shortwave carrier. These generally require special equipment to decode, such as software on a computer equipped with a sound card. Note that on modern computer-driven systems, digital modes are typically sent by coupling a computer's sound output to the SSB input of a radio. Some established users of the shortwave radio bands may"
        },
        {
          "id": "7704763",
          "contents": "UMTS\n(TM), Unacknowledge Mode (UM), Acknowledge Mode (AM). The functionality of AM entity resembles TCP operation whereas UM operation resembles UDP operation. In TM mode, data will be sent to lower layers without adding any header to SDU of higher layers. MAC handles the scheduling of data on air interface depending on higher layer (RRC) configured parameters. The set of properties related to data transmission is called Radio Bearer (RB). This set of properties decides the maximum allowed data in a TTI (Transmission Time Interval). RB includes RLC information and RB mapping. RB mapping decides the mapping between RB<->logical channel<->transport channel."
        },
        {
          "id": "11201954",
          "contents": "\"IEEE 802.15\"\nCFR 15.255 in North America). The millimeter-wave WPAN allows very high data rate, short range (10 m) for applications including high speed internet access, streaming content download (video on demand, HDTV, home theater, etc.), real time streaming and wireless data bus for cable replacement. A total of three PHY modes were defined in the standard: IEEE 802.15.4-2003 (Low Rate WPAN) deals with low data rate but very long battery life (months or even years) and very low complexity. The standard defines both the physical (Layer 1) and data-link (Layer 2) layers of the OSI model. The first edition of the"
        },
        {
          "id": "19222557",
          "contents": "\"Scalable video multicast\"\nService (MBS) over the WiMAX, the Multimedia Broadcast/Multicast Service (MBMS) within the LTE, the Digital Video Broadcasting services (e.g., DVB-T, DVB-H) defined in European Telecommunication Standard (ETS), and the MediaFLO presented by Qualcomm. In mobile networks, all frames with multicast Receiver Address are transmitted at one of the rates included in a basic rate set. In order to guarantee coverage to all associated users, the transmission rate is typically fixed to one of the low basic rates. This limits the rate at which multicast data can be sent, for example, high-definition video is hard to send via multicast. To address"
        },
        {
          "id": "20047794",
          "contents": "\"Multicast-broadcast single-frequency network\"\nMulticast-broadcast single-frequency network Multimedia Broadcast multicast service Single Frequency Network (MBSFN) is a communication channel defined in the fourth-generation cellular networking standard called Long Term Evolution (LTE). The transmission mode is intended as a further improvement of the efficiency of the enhanced Multimedia Broadcast Multicast Service (eMBMS) service, which can deliver services such as mobile TV using the LTE infrastructure, and is expected to compete with dedicated mobile/handheld TV broadcast systems such as DVB-H and DVB-SH. This enables network operators to offer mobile TV without the need for additional expensive licensed spectrum and without requiring new infrastructure and end-user devices."
        },
        {
          "id": "20615901",
          "contents": "\"Shortwave bands\"\nShortwave bands Shortwave bands are frequency allocations for use within the shortwave radio spectrum (the upper MF band and all of the HF band). They are the primary medium for applications such as maritime communications, international broadcasting and worldwide amateur radio activity because they take advantage of ionospheric skip propagation to send data around the world. The bands are conventionally stated in wavelength, measured in metres. Propagation behavior on the shortwave bands depends on the time of day, the season and the level of solar activity. Most international broadcasters use amplitude modulation with 5 kHz steps between channels; a few"
        }
    ]
    # === 1. 构造最小可用 config（只保留 SentenceRerankTool 真正会用到的字段） ===
    example_config = {
        # 编码相关（参考 snn_retriever.py: example_config）
        "retrieval_method": "e5",  # 与构建索引时使用的 encoder 保持一致
        "retrieval_model_path": "/root/mount/Models/e5-base-v2",
        "retrieval_query_max_length": 512,
        "retrieval_use_fp16": True,
        "retrieval_pooling_method": "mean",
        "instruction": "query: ",
        # 句子过滤排序相关（参考 exp.py: sentence_reserve_ratio / alpha / max_context_words）
        "sentence_reserve_ratio": 0.2,  # 句子保留比例
        # "sentence_rank_alpha": 0.8, # 旧版线性加权（已弃用）
        "sentence_rank_rho": 0.98, # 语义保真度阈值
        "sentence_rank_max_context_words": 100, # 上下文窗口的最大长度
        
        "gpu_id": "1",
    }

    # 根据当前机器情况选择 device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SentenceRerankTool Demo] Using device: {device}")

    # === 2. 初始化工具 ===
    rerank_tool = SentenceRerankTool_v2(config=example_config, device=device)

    # === 3. 构造 query 向量 ===
    demo_query = "Isabella Kelly was born at a ruined castle characterized as one of the most isolated fortifications in Britain by who?"
    # 使用与检索相同的 encoder 编码 query，并做一次 L2 归一化
    query_emb_np = rerank_tool.encoder.encode([demo_query])[0]
    query_emb = torch.from_numpy(np.array(query_emb_np)).to(device)
    query_emb = query_emb / query_emb.norm(dim=-1, keepdim=True)

    # === 4. 将示例 retrieval_result 转为 SentenceRerankTool 期望的格式 ===
    # `sentence_rank*` 接口默认从字段 "contents" 中读取文本，这里直接复用原始结果。
    demo_retrieval_results = retrieval_result

    # === 5. 调用基础版本的句子重排序 ===
    # print("\n[SentenceRerankTool Demo] Running sentence_rank_single ...")
    # basic_results = rerank_tool.sentence_rank_single(
    #     query_emb=query_emb,
    #     retrieval_results=demo_retrieval_results,
    #     sentence_reserve_ratio=example_config["sentence_reserve_ratio"],
    # )
    # print(f"  - sentence_rank_single 返回段落数: {len(basic_results)}")
    # if basic_results:
    #     print(f"  - Top1 contents (truncated): {basic_results[0]['contents'][:200]}...")

    # === 6. 调用 Plus 版本（动态上下文 + 加权嵌入） ===
    print("\n[SentenceRerankTool Demo] Running sentence_rank_plus_single ...")
    plus_results = rerank_tool.sentence_rank_plus_single(
        query_emb=query_emb,
        retrieval_results=demo_retrieval_results,
        sentence_reserve_ratio=example_config["sentence_reserve_ratio"],
        rho=example_config["sentence_rank_rho"],
        max_context_words=example_config["sentence_rank_max_context_words"],
    )
    print(f"  - sentence_rank_plus_single 返回段落数: {len(plus_results)}")
    if plus_results:
        # 美观打印
        import json
        print(json.dumps(plus_results, indent=4, ensure_ascii=False))
