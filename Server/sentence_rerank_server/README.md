# 句子重排序服务 (Sentence Rerank Server)

基于 `SentenceRerankTool` 的 FastAPI 异步高并发服务，提供句子级别的检索结果过滤和重排序功能。

## 功能特性

- ✅ **异步高并发**：基于 FastAPI 和 asyncio，支持大量并发请求
- ✅ **本地/在线部署**：可部署在本地或远程服务器
- ✅ **GPU 加速**：支持 CUDA 加速的模型推理
- ✅ **批量处理**：支持单个和批量请求处理
- ✅ **健康检查**：提供健康检查端点，便于监控
- ✅ **自动重试**：客户端支持自动重试机制

## 目录结构

```
sentence_rerank_server/
├── server.py          # FastAPI 服务主程序
├── client.py          # 客户端连接器
├── test_server.py     # 服务测试脚本
├── test_client.py     # 客户端测试脚本
└── README.md          # 本文档
```

## 快速开始

### 1. 安装依赖

```bash
pip install fastapi uvicorn httpx pydantic
```

### 2. 启动服务

#### 方式一：直接运行（推荐，支持批处理和 GPU ID）

```bash
cd sentence_rerank_server

# 基本启动（使用默认 GPU）
python server.py --host 0.0.0.0 --port 8001

# 指定 GPU ID（使用第一块 GPU）
python server.py --host 0.0.0.0 --port 8001 --gpu-id 0

# 指定 GPU ID 并自定义批处理参数
python server.py --host 0.0.0.0 --port 8001 --gpu-id 0 --batch-size 16 --batch-timeout 0.2

# 禁用批处理模式（使用传统单请求处理）
python server.py --host 0.0.0.0 --port 8001 --gpu-id 0 --no-batch

# 指定设备（支持 cuda:0, cuda:1, cpu 等）
python server.py --host 0.0.0.0 --port 8001 --device cuda:1
```

#### 方式二：使用 uvicorn

```bash
cd sentence_rerank_server
uvicorn server:app --host 0.0.0.0 --port 8001 --workers 1
```

#### 方式三：开发模式（自动重载）

```bash
python server.py --host 0.0.0.0 --port 8001 --reload --gpu-id 0
```

### 3. 配置环境变量（可选）

```bash
export SENTENCE_RERANK_DEVICE=cuda  # 或 cpu
export RETRIEVAL_MODEL_PATH=/path/to/e5-base-v2
export RETRIEVAL_QUERY_MAX_LENGTH=512
export RETRIEVAL_USE_FP16=True
export RETRIEVAL_POOLING_METHOD=mean
export RETRIEVAL_INSTRUCTION="query: "
```

### 4. 测试服务

```bash
# 测试服务健康状态
curl http://localhost:8001/health

# 测试过滤功能
curl -X POST http://localhost:8001/filter \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is machine learning?",
    "retrieval_results": [
      {
        "id": "1",
        "contents": "Machine Learning\nMachine learning is a subset of AI."
      }
    ],
    "config": {
      "sentence_reserve_ratio": 0.5,
      "sentence_rank_alpha": 0.8,
      "sentence_rank_max_context_words": 100
    }
  }'
```

## API 文档

服务启动后，可以访问以下地址查看自动生成的 API 文档：

- Swagger UI: http://localhost:8001/docs
- ReDoc: http://localhost:8001/redoc

## API 端点

### 1. GET `/`

返回服务基本信息。

**响应示例：**
```json
{
  "service": "句子重排序服务",
  "version": "1.0.0",
  "status": "running",
  "device": "cuda"
}
```

### 2. GET `/health`

健康检查端点。

**响应示例：**
```json
{
  "status": "healthy",
  "device": "cuda"
}
```

### 3. POST `/filter`

过滤单个查询的检索结果。

**请求体：**
```json
{
  "question": "查询问题文本",
  "retrieval_results": [
    {
      "id": "文档ID",
      "contents": "标题\n文档内容"
    }
  ],
  "config": {
    "sentence_reserve_ratio": 0.7,
    "sentence_rank_alpha": 0.8,
    "sentence_rank_max_context_words": 100
  }
}
```

**响应：**
```json
{
  "filtered_results": [
    {
      "id": 1,
      "contents": "(Title: 标题): 过滤后的句子内容",
      "sentence_avg_score": 0.85
    }
  ],
  "status": "success"
}
```

### 4. POST `/batch_filter`

批量过滤多个查询的检索结果。

**请求体：**
```json
[
  {
    "question": "问题1",
    "retrieval_results": [...],
    "config": {...}
  },
  {
    "question": "问题2",
    "retrieval_results": [...],
    "config": {...}
  }
]
```

**响应：**
```json
{
  "results": [
    {
      "filtered_results": [...],
      "status": "success"
    },
    {
      "filtered_results": [...],
      "status": "success"
    }
  ],
  "total": 2
}
```

## 客户端使用

### Python 客户端

```python
import asyncio
from sentence_rerank_server.client import SentenceRerankClient

async def main():
    # 方式一：使用上下文管理器（推荐）
    async with SentenceRerankClient(base_url="http://localhost:8001") as client:
        filtered_results = await client.filter_retrieval_results(
            question="What is machine learning?",
            retrieval_results=[
                {
                    "id": "1",
                    "contents": "Machine Learning\nMachine learning is a subset of AI."
                }
            ],
            config={
                "sentence_reserve_ratio": 0.5,
                "sentence_rank_alpha": 0.8,
                "sentence_rank_max_context_words": 100,
            }
        )
        print(filtered_results)
    
    # 方式二：手动管理连接
    client = SentenceRerankClient(base_url="http://localhost:8001")
    await client.connect()
    try:
        filtered_results = await client.filter_retrieval_results(...)
    finally:
        await client.close()

asyncio.run(main())
```

### 在 APG Pipeline 中使用

参见 `apg_ppl/src/pipeline/ppl.py` 中的集成示例。

## 配置参数

### 服务端配置

| 参数 | 环境变量 | 默认值 | 说明 |
|------|---------|--------|------|
| 设备 | `SENTENCE_RERANK_DEVICE` | `cuda` (如果可用) | 计算设备：`cuda` 或 `cpu` |
| 模型路径 | `RETRIEVAL_MODEL_PATH` | `/root/mount/Models/e5-base-v2` | E5 模型路径 |
| 最大长度 | `RETRIEVAL_QUERY_MAX_LENGTH` | `512` | 查询最大长度 |
| FP16 | `RETRIEVAL_USE_FP16` | `True` | 是否使用 FP16 |
| 池化方法 | `RETRIEVAL_POOLING_METHOD` | `mean` | 池化方法 |
| 指令前缀 | `RETRIEVAL_INSTRUCTION` | `query: ` | 查询指令前缀 |

### 请求配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `sentence_reserve_ratio` | `0.7` | 句子保留比例（0-1） |
| `sentence_rank_alpha` | `0.8` | 加权嵌入的权重（0-1） |
| `sentence_rank_max_context_words` | `100` | 上下文窗口的最大字数 |

## 性能优化

### v2.0 优化特性（新增）

1. **批处理队列机制**：
   - 自动收集多个请求并批量处理，利用 `sentence_rank_plus_batch` API 提升性能
   - 使用时间窗口（默认 100ms）和批次大小（默认 8）双重触发机制
   - 批处理比单个处理快很多，特别是在 GPU 上时

2. **GPU ID 支持**：
   - 可通过 `--gpu-id` 参数指定使用的 GPU（如 `--gpu-id 0` 使用第一块 GPU）
   - 支持 `--device` 参数直接指定设备（如 `--device cuda:1`）

3. **可配置的批处理参数**：
   - `--batch-size`: 批处理批次大小（默认 8）
   - `--batch-timeout`: 批处理时间窗口，单位秒（默认 0.1）
   - `--max-workers`: 批处理内部的并行线程数（默认 4）
   - `--no-batch`: 禁用批处理模式（使用传统的单请求处理）

### 通用优化

1. **并发处理**：服务使用 `asyncio.run_in_executor` 将 CPU/GPU 密集型任务放到线程池中执行，避免阻塞事件循环
2. **连接池**：客户端使用连接池复用 HTTP 连接，减少连接开销
3. **批量请求**：使用 `/batch_filter` 端点可以更高效地处理多个请求
4. **GPU 加速**：确保服务运行在 GPU 上以获得最佳性能

## 故障排查

### 服务无法启动

1. 检查端口是否被占用：`lsof -i :8001`
2. 检查模型路径是否正确
3. 检查 CUDA 是否可用（如果使用 GPU）

### 请求超时

1. 增加客户端超时时间：`SentenceRerankClient(timeout=600.0)`
2. 检查服务负载，考虑增加服务实例

### 内存不足

1. 减少 `workers` 数量（建议为 1）
2. 使用 FP16 模式：`RETRIEVAL_USE_FP16=True`
3. 减少批量大小

## 部署建议

### 本地部署

```bash
python server.py --host 0.0.0.0 --port 8001
```

### 生产环境部署

1. 使用 `gunicorn` + `uvicorn` workers：
```bash
gunicorn server:app -w 1 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8001
```

2. 使用 `systemd` 或 `supervisor` 管理服务

3. 使用 `nginx` 作为反向代理和负载均衡

### Docker 部署

```dockerfile
FROM python:3.9

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY sentence_rerank_server/ ./sentence_rerank_server/
COPY apg_ppl/ ./apg_ppl/

ENV PYTHONPATH=/app

CMD ["python", "sentence_rerank_server/server.py", "--host", "0.0.0.0", "--port", "8001"]
```

## 许可证

与主项目保持一致。

