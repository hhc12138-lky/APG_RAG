# APG_RAG-FullServer 系统测试执行计划（仅计划，不写代码）

## 1. 项目理解（简要）
整体架构为前端 `frontend`（Vue3）+ 后端 `llm_backend`（FastAPI）+ 外部检索/模型服务（`/root/mount/ReasoningRAG/APG_RAG/Server` 目录下相关服务）。后端入口为 `llm_backend/run.py` 启动 `main.py`，核心接口为 `/api/apg`（APG 推理 SSE）与鉴权/会话接口。APG 流程由 `ApgService` 调用 `APGPipeline_Simple`，执行迭代式规划、检索、推理与最终总结。Pipeline 内部有 `Timer / TimerManager` 但目前未对外输出。测试目标依据 `/root/mount/ReasoningRAG/APG_RAG/APG_RAG-FullServer/plan.txt`。 
## 2. 测试目标与范围
目标：
1. 端到端响应时间（用户请求到最终回答）
2. 关键阶段累计耗时：累计检索时间、累计信息去噪时间、累计 APG 推理时间
3. 并发性能：不同并发数下的平均响应时间与吞吐量

范围限定为 APG SSE 链路 `POST /api/apg`，数据集使用 `/root/mount/ReasoningRAG/APG_RAG/dataset/hotpotqa_sample/dev_sample_100.jsonl` 的 30 条（默认，可参数化）。非范围包括前端 UI、文件上传链路、`/api/rag/chat`。 
## 3. 测试数据与采样规则
数据文件为 `/root/mount/ReasoningRAG/APG_RAG/dataset/hotpotqa_sample/dev_sample_100.jsonl`。默认取前 30 条（可复现，最简单）。问题字段为 `question`，发送格式为 `messages = [{"role": "user", "content": <question>}]`。并发测试样本数默认 20 条（可在脚本参数中覆盖）。建议预热 1-2 条不计入统计。 
## 4. 指标定义与采集方式
指标定义：
1. 累计检索时间：检索服务调用耗时之和
2. 累计信息去噪时间：句子重排 + refiner 耗时之和（仅 `APG_USE_SENTENCE_FILTER=true` 时有效）
3. 累计 APG 推理时间：规划模块 + answer + retrieve_node_reason + graph_reason 耗时累计
4. 端到端响应时间：客户端从发请求到收到 `apg_done` 的总耗时

采集方式需要改动：Pipeline 输出结构化计时信息，`ApgService` 在 `apg_done` payload 透出 `timings`，测试脚本从 SSE 读取。 
## 5. 执行步骤（运行级）
1. 启动检索服务与 LLM 服务
2. 启动后端（`llm_backend/run.py` 或 `./start_all.sh`）
3. 检查 `llm_backend/.env` 与 `llm_backend/apgenv.env` 配置
4. 运行单并发测试（30 条顺序，含预热）
5. 运行并发测试（并发 1、5、10）
6. 输出 JSON/CSV 与汇总表

## 6. 需要新增或修改的代码与脚本（仅计划）
后端计时输出改动：
1. `llm_backend/apg_simple/pipeline/ppl_simple.py`：在单问结束后返回结构化计时统计，补充检索、句子过滤、规划、推理的子计时
2. `llm_backend/app/services/apg_service.py`：接收并透出计时数据，在 `apg_done` payload 增加 `timings`

并发测试支持（重要）：现状为 `asyncio.Lock` 强制串行。计划改为 `asyncio.Semaphore`，新增环境变量 `APG_MAX_CONCURRENCY`（默认 1，测试设为 5 或 10）。已确认允许修改并发锁。 
测试执行脚本（新增到 `System_test/`）：
1. `run_apg_system_test.py`：读取 50 条，鉴权、建会话、调用 `/api/apg`，解析 SSE，记录端到端耗时与 `apg_done.timings`
2. `run_apg_concurrency_test.py`：支持并发度参数，输出平均响应时间与吞吐量
3. `metrics_summary.py`：汇总 JSON/CSV，输出表格结果

结果目录规划：
`System_test/results/` 下保存 `single_run.jsonl`、`concurrency_run_{n}.jsonl` 与 `summary.md`。 
## 7. 风险与注意事项
并发锁会导致并发测试失真，必须可配置并发。检索服务未启动会导致 APG 失败。句子过滤已确认开启，需要 `APG_SENTENCE_RERANK_URL` 可用。模型 API Key 必须配置，否则 APG 初始化失败。并发测试会显著增加 GPU 占用。 
## 8. 计划落地目录结构（目标）
```
APG_RAG-FullServer/
  System_test/
    plan.md
    run_apg_system_test.py
    run_apg_concurrency_test.py
    metrics_summary.py
    results/
      single_run.jsonl
      concurrency_run_1.jsonl
      concurrency_run_5.jsonl
      concurrency_run_10.jsonl
      summary.md
```

## 9. 已确认的执行参数
1. 允许修改 APG 并发锁（`APG_MAX_CONCURRENCY`）
2. 开启句子过滤（统计去噪时间）
3. 并发测试默认 20 条样本（可配置）
