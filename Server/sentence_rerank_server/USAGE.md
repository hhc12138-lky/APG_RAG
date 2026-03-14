# 使用指南

## 快速开始

### 1. 启动服务

```bash
cd sentence_rerank_server
python server.py --host 0.0.0.0 --port 8001
```

### 2. 配置 APG Pipeline 使用服务模式

在 `exp.py` 或配置文件中设置：

```python
config = {
    # ... 其他配置 ...
    
    # 句子重排序服务配置
    "sentence_rerank_service_url": "http://localhost:8001",  # 服务地址
    "sentence_rerank_service_timeout": 300.0,  # 超时时间（秒）
    
    # 句子过滤参数（这些参数会传递给服务）
    "sentence_reserve_ratio": 0.5,
    "sentence_rank_alpha": 0.8,
    "sentence_rank_max_context_words": 100,
}
```

### 3. 使用本地模式（不设置服务URL）

如果不设置 `sentence_rerank_service_url` 或设置为 `None`，将使用本地模式：

```python
config = {
    # ... 其他配置 ...
    
    "sentence_rerank_service_url": None,  # 使用本地模式
    
    # 句子过滤参数
    "sentence_reserve_ratio": 0.5,
    "sentence_rank_alpha": 0.8,
    "sentence_rank_max_context_words": 100,
}
```

## 模式对比

| 特性 | 本地模式 | 服务模式 |
|------|---------|---------|
| 初始化 | 直接初始化 `SentenceRerankTool` | 创建 `SentenceRerankClient` 连接器 |
| 调用方式 | 同步调用 | 异步调用（通过 HTTP） |
| 并发性能 | 受限于单进程 | 支持高并发 |
| 资源隔离 | 与主进程共享资源 | 独立进程，资源隔离 |
| 适用场景 | 单机小规模使用 | 多进程/分布式部署 |

## 测试

### 测试服务

```bash
python test_server.py
```

### 测试客户端

```bash
python test_client.py
```

## 常见问题

### Q: 如何知道当前使用的是哪种模式？

A: 查看启动日志，会显示：
- `[APGPipeline] 使用句子重排序服务模式: http://...`
- `[APGPipeline] 使用句子重排序本地模式，设备: cuda`

### Q: 服务模式下的性能如何？

A: 服务模式通过 HTTP 通信，会有一定的网络开销，但支持更好的并发和资源隔离。对于高并发场景，建议使用服务模式。

### Q: 如何部署到远程服务器？

A: 
1. 在远程服务器上启动服务：
```bash
python server.py --host 0.0.0.0 --port 8001
```

2. 在本地配置中使用远程地址：
```python
"sentence_rerank_service_url": "http://远程服务器IP:8001"
```

### Q: 服务启动失败怎么办？

A: 
1. 检查端口是否被占用：`lsof -i :8001`
2. 检查模型路径是否正确
3. 检查 CUDA 是否可用（如果使用 GPU）

