#!/bin/bash

# ==================== 配置参数 ====================
# 根路径前缀配置（二选一）
# ROOT_PREFIX=/root/mount
ROOT_PREFIX=/mount/nfs/Dataset/lky_rag_lab

# 数据路径配置
file_path=${ROOT_PREFIX}/FlashRAG/FlashRAG_datasets/corpus/retrieval-corpus/
# index_file=$file_path/e5_Flat.index
# corpus_file=$file_path/wiki-18.jsonl
index_file=$file_path/wiki18_100w_e5_index/data00/jiajie_jin/flashrag_indexes/wiki_dpr_100w/e5_flat_inner.index
corpus_file=$file_path/wiki_dpr_100w/wiki_dump.jsonl

# # for test
# file_path=${ROOT_PREFIX}/ReasoningRAG/CorpusAndDataset/test_corpus
# index_file=$file_path/e5_Flat.index
# corpus_file=$file_path/debug_wiki_dump_1w.jsonl

# 检索器配置
retriever_name=e5
# retriever_path=${ROOT_PREFIX}/Models/e5-base-v2
retriever_path=${ROOT_PREFIX}/Models/e5-base-v2


# 服务配置
port=5510              # 服务端口号     6274是10.1.20.201的agent容器的端口；5510是10.1.20.200的mcp_agent容器的端口
host="0.0.0.0"         # 服务监听地址 (0.0.0.0 表示监听所有网络接口)
workers=1              # 工作进程数 (建议设置为1，除非有特殊需求)
                       # 注意：使用多个workers时，每个worker都会加载独立的retriever实例，会消耗更多GPU内存

# 检索参数
topk=3                 # 每个查询默认返回的文档数量

# GPU加速 (取消注释以启用GPU加速)
# use_gpu_flag="--faiss_gpu"

# GPU配置
gpu_id=1             # 使用的GPU ID (0或1，对应两张3090)
max_batch_size=32      # 批处理最大大小
max_wait_time=0.05     # 批处理最大等待时间（秒）

# ==================== 启动服务 ====================
# 构建命令参数
cmd_args=(
    --index_path "$index_file"
    --corpus_path "$corpus_file"
    --topk "$topk"
    --retriever_name "$retriever_name"
    --retriever_model "$retriever_path"
    --port "$port"
    --host "$host"
    --gpu_id "$gpu_id"
    --max_batch_size "$max_batch_size"
    --max_wait_time "$max_wait_time"
)

# 如果启用了GPU，添加GPU参数
if [ -n "$use_gpu_flag" ]; then
    cmd_args+=("$use_gpu_flag")
fi

# 执行命令
echo "启动检索服务器..."
echo "GPU ID: $gpu_id"
echo "端口: $port"
echo "批处理大小: $max_batch_size"
echo "批处理等待时间: ${max_wait_time}s"
# python ${ROOT_PREFIX}/ReasoningRAG/APG_RAG/Server/retriever_fastapi/retrieval_server.py "${cmd_args[@]}"
python ${ROOT_PREFIX}/ReasoningRAG/APG_RAG/Server/retriever_fastapi/retrieval_server.py "${cmd_args[@]}"

