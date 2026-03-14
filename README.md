# APG-RAG: Adaptive Planning Graph RAG for Multi-Hop Question Answering

基于自适应规划与双级信息去噪的RAG多跳问答系统

## 项目概述

本项目是论文《基于自适应规划与双级信息去噪的RAG多跳问答方法》的完整代码实现，包含两种核心RAG方法：

1. **PRD²-RAG** (Planning-Retrieval Dual-Denoising RAG) - 基于双级信息去噪的RAG多跳问答方法
2. **APG-RAG** (Adaptive Planning Graph RAG) - 基于自适应规划图的RAG多跳问答方法

### 研究背景

在开放域多跳问答任务中，传统RAG方法面临以下挑战：
- **检索噪声**：检索器返回的文档包含语义相关但事实无关的干扰文本，误导模型推理
- **推理路径失控**：线性检索流程导致上下文累积、信息冗余，推理链条容易偏离正确路径
- **上下文限制**：多轮检索产生的上下文容易超出模型处理能力

### 核心创新

#### PRD²-RAG（第3章）
- **问题分解与编排**：将复杂问题拆分为有序的检索/推理子任务，通过占位符机制传递中间结果
- **句子级去噪**：基于残差式语义重建的动态上下文窗口过滤，保留相关句子，去除冗余信息
- **去噪模型精炼**：通过自动化噪声数据构造训练专门的去噪模型，识别语义干扰文本

#### APG-RAG（第4章）
- **自适应规划图**：将多跳推理建模为有向无环图(DAG)，循环执行"规划-执行-图更新"
- **图视图投影**：根据当前任务需求从推理图中选取相关子图，降低token消耗
- **分支扩展机制**：当推理路径无法获得有效证据时，创建分支探索替代路径

---

## 代码框架与目录结构

```
APG_RAG/
├── apg_ppl/                    # APG核心算法实现（PRD²-RAG + APG-RAG）
│   ├── src/
│   │   ├── pipeline/           # 流水线实现
│   │   │   ├── ppl.py          # 完整版APG流水线
│   │   │   └── ppl_simple.py   # 简化版APG流水线
│   │   ├── module/             # 核心功能模块
│   │   │   ├── graph.py        # 自适应规划图(DAG)实现
│   │   │   ├── planning_module.py      # 规划模块：问题分解与编排
│   │   │   ├── reasoning_module.py     # 推理模块：子任务执行
│   │   │   ├── sentence_rerank_module.py   # 句子级去噪实现
│   │   │   ├── denoise_refiner_module.py   # 去噪模型模块
│   │   │   └── simple_refiner_module.py    # 简化精炼模块
│   │   └── snnRetriever/       # 邻域归一化相似度检索器
│   ├── utils/                  # 工具函数
│   ├── exp.py                  # 实验运行入口
│   └── my_config.yaml          # 实验配置文件
│
├── flashrag/                   # FlashRAG框架扩展
│   ├── generator/              # 生成器模块
│   │   ├── generator.py        # 基础生成器
│   │   ├── openai_generator.py # OpenAI API生成器
│   │   └── ...
│   ├── retriever/              # 检索器模块
│   │   ├── api_dense_retriever.py  # API密集检索器
│   │   ├── local_retriever.py      # 本地检索器
│   │   └── ...
│   ├── pipeline/               # FlashRAG流水线
│   ├── dataset/                # 数据集处理
│   ├── evaluator/              # 评估指标
│   ├── prompt/                 # 提示模板
│   ├── utils/                  # 工具函数
│   └── flashrag实验复现/       # 对比实验代码
│
├── Server/                     # 支撑服务（检索与重排序服务）
│   ├── retriever_fastapi/      # 向量检索服务
│   │   ├── retrieval_server.py # FastAPI检索服务
│   │   ├── client_example.py   # 客户端示例
│   │   └── 使用指南.md
│   ├── sentence_rerank_server/ # 句子重排序服务
│   │   ├── server.py           # 句子级去噪服务
│   │   ├── client.py           # 客户端调用
│   │   └── README.md
│   └── vLLM/                   # vLLM部署脚本
│       ├── start_qwen2.5.sh    # Qwen模型启动脚本
│       ├── config.yaml         # 模型配置
│       └── test.py             # 测试脚本
│
├── APG_RAG-FullServer/         # 完整Web服务系统（第5章）
│   ├── llm_backend/            # FastAPI后端服务
│   │   ├── main.py             # 主应用入口
│   │   ├── run.py              # 启动脚本
│   │   ├── apg_simple/         # APG核心代码集成
│   │   ├── app/                # 应用模块
│   │   │   ├── api/            # API路由
│   │   │   ├── core/           # 核心配置
│   │   │   ├── models/         # 数据模型
│   │   │   └── services/       # 业务服务
│   │   ├── requirements.txt    # Python依赖
│   │   ├── .env                # 环境变量配置
│   │   └── apgenv.env          # APG专项配置
│   ├── frontend/               # Vue3前端
│   │   ├── src/                # 源代码
│   │   ├── vite.config.ts      # Vite配置
│   │   └── package.json        # Node依赖
│   ├── start_all.sh            # 一键启动脚本
│   ├── stop_all.sh             # 一键停止脚本
│   └── 启动说明.md             # 详细启动文档
│
└── Doc/                        # 文档
    └── 论文简述.md             # 论文核心内容简述
```

### 模块详细说明

#### 1. apg_ppl - 核心算法实现

| 文件 | 说明 |
|------|------|
| `src/pipeline/ppl.py` | 完整版APG流水线，包含所有模块 |
| `src/pipeline/ppl_simple.py` | 简化版流水线，性能优化版本 |
| `src/module/graph.py` | APG自适应规划图DAG实现，包含节点管理、边依赖、状态控制 |
| `src/module/planning_module.py` | 规划模块：将问题分解为子任务，支持检索任务(R)和推理任务(I) |
| `src/module/reasoning_module.py` | 推理模块：执行子任务，维护答案字典，处理占位符替换 |
| `src/module/sentence_rerank_module.py` | 句子级去噪：残差式语义重建、动态上下文窗口、语义保真约束 |
| `src/module/denoise_refiner_module.py` | 去噪推理模型：识别语义干扰文本，输出有效证据或None |
| `src/module/simple_refiner_module.py` | 简化精炼模块：轻量级证据筛选 |
| `exp.py` | 实验入口，支持HotpotQA、MuSiQue、2WikiMultiHopQA等数据集 |

#### 2. flashrag - RAG基础设施

基于[FlashRAG](https://github.com/RUC-NLPIR/FlashRAG)框架扩展，提供：
- **检索器**：支持E5、BM25、DPR等多种检索模型，支持FAISS索引和API检索
- **生成器**：支持HuggingFace、vLLM、OpenAI API等多种推理后端
- **评估器**：EM、F1、ACC、Precision、Recall等指标
- **流水线**：标准化的RAG流程抽象

#### 3. Server - 支撑服务

| 服务 | 端口(默认) | 说明 |
|------|-----------|------|
| `retriever_fastapi` | 5510 | 向量检索服务，支持Wikipedia等大规模语料库 |
| `sentence_rerank_server` | 8003 | 句子级重排序服务，实现NNS检索和语义重建 |
| `vLLM` | - | 大模型推理服务部署脚本 |

#### 4. APG_RAG-FullServer - 完整Web系统

分层架构设计：
- **用户交互层**：Vue3前端，支持对话界面、知识库管理、推理可视化
- **问答服务层**：FastAPI后端，会话管理、用户认证、SSE流式响应
- **检索与推理层**：APG核心算法集成，多轮检索与推理编排
- **知识存储层**：向量数据库、SQLite用户数据

---

## 快速启动

### 一、实验环境启动（算法验证）

用于复现论文实验结果，在标准多跳问答数据集上测试。

#### 1. 启动支撑服务

**向量检索服务（必需）**
```bash
cd Server/retriever_fastapi
# 配置 retrieval_server.py 中的模型路径和索引路径
python retrieval_server.py
# 默认监听 0.0.0.0:5510
```

**句子重排序服务（可选，用于PRD²-RAG句子级去噪）**
```bash
cd Server/sentence_rerank_server
pip install -r requirements.txt
python server.py
# 默认监听 0.0.0.0:8003
```

**vLLM服务（如使用本地模型）**
```bash
cd Server/vLLM
# 修改 config.yaml 配置模型路径
./start_qwen2.5.sh
```

#### 2. 配置实验参数

编辑 `apg_ppl/my_config.yaml`：
- `model2path`: 配置本地模型路径
- `retrieval_method`: 选择检索方法(e5/bm25)
- `framework`: 选择推理框架(hf/vllm/openai)

编辑 `apg_ppl/exp.py`：
- `DATASET_CONFIGS`: 配置数据集路径
- `WIKI_URL/WIKI_PORT`: 配置检索服务地址
- `SENT_RANK_URL`: 配置重排序服务地址
- `USE_SENTENCE_FILTER`: 是否启用句子级去噪
- `MAX_ITERATIONS`: 最大迭代次数

#### 3. 运行实验

```bash
cd apg_ppl
python exp.py
```

实验结果将保存至 `apg_ppl/output/` 目录。

### 二、完整Web系统启动（第5章系统）

#### 方式一：一键启动（推荐）

```bash
cd APG_RAG-FullServer
chmod +x start_all.sh stop_all.sh
./start_all.sh
```

启动成功后：
- 后端健康检查：`http://127.0.0.1:5500/health`
- 前端访问地址：`http://127.0.0.1:5505`
- 日志目录：`logs/dev_runner/`

停止服务：
```bash
./stop_all.sh
```

#### 方式二：手动启动（调试）

**1. 启动后端**

```bash
cd APG_RAG-FullServer/llm_backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env  # 编辑 .env 配置API密钥
vim apgenv.env        # 配置APG专项参数

python run.py
# 监听 0.0.0.0:5500
```

**2. 启动前端**

```bash
cd APG_RAG-FullServer/frontend
npm install
npm run dev
# 监听 0.0.0.0:5505
```

#### 配置文件说明

**后端基础配置** (`llm_backend/.env`):
```bash
# LLM API配置
DEEPSEEK_API_KEY=your_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_CHAT_MODEL=deepseek-chat

# Embedding配置
EMBEDDING_API_KEY=your_key
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=BAAI/bge-m3

# 数据库（默认SQLite）
SQLITE_PATH=./data/SQLite_database
```

**APG专项配置** (`llm_backend/apgenv.env`):
```bash
# 检索服务地址
APG_RETRIEVAL_BASE_URL=http://10.1.20.200:5510

# 迭代上限
APG_MAX_ITERATIONS=8

# 模型路由
PLAN_MODEL=deepseek-chat
PLAN_API_KEY=your_key
PLAN_BASE_URL=https://api.deepseek.com

REASON_MODEL=deepseek-chat
REASON_API_KEY=your_key
REASON_BASE_URL=https://api.deepseek.com
```

#### API接口清单

| 接口 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/api/chat` | POST | 普通对话（SSE流） |
| `/api/apg` | POST | APG推理（SSE结构化事件流） |
| `/api/conversations` | POST | 创建会话 |
| `/api/conversations/user/{user_id}` | GET | 获取用户会话列表 |
| `/api/conversations/{id}/messages` | GET | 获取会话消息 |
| `/api/register` | POST | 用户注册 |
| `/api/token` | POST | 用户登录 |

#### APG SSE事件说明

`/api/apg` 返回结构化SSE事件，用于前端推理可视化：

```json
{
  "request_id": "uuid",
  "seq": 1,
  "event": "apg_iter_graph",
  "payload": {
    "iter_num": 1,
    "action_type": "plan/retrieve/reason",
    "items_count": 3,
    "graph_json": {
      "nodes": [...],
      "edges": [...],
      "metadata": {...}
    }
  },
  "ts": 1234567890
}
```

主要事件类型：
- `apg_started` - 推理开始
- `apg_iter_graph` - 迭代图更新（用于可视化）
- `apg_answer_chunk` - 答案文本流
- `apg_answer_done` - 答案生成完成
- `apg_done` - 整个推理流程结束
- `apg_error` - 错误信息

---

## 依赖要求

### Python依赖

```bash
# 核心算法
pip install torch transformers accelerate
pip install faiss-cpu  # 或 faiss-gpu
pip install numpy pandas pyyaml
pip install python-dotenv
pip install httpx aiohttp

# FlashRAG
pip install flashrag  # 或本地安装

# 完整系统
pip install fastapi uvicorn sqlalchemy
pip install pydantic passlib python-jose

# 前端
npm install  # Node.js 16+
```

### 硬件要求

- **算法实验**：GPU显存 16GB+（7B模型），24GB+（32B模型）
- **完整系统**：支持CPU/GPU部署，推荐32GB内存

---

## 数据集支持

| 数据集 | 说明 | 配置路径 |
|--------|------|----------|
| HotpotQA | 两跳事实型问答 | `dataset/hotpotqa_sample` |
| MuSiQue | 多跳复杂推理 | `dataset/musique_dev_sample_100` |
| 2WikiMultiHopQA | 维基多跳问答 | `dataset/2wikimultihopqa_dev_sample_100` |
| ComplexWebQuestions | 复杂网络问题 | `dataset/complex_web_questions_test_sample_100` |
| Bamboogle | 隐式多跳推理 | `dataset/datasets/bamboogle` |

---

## 引用

如果您使用了本项目的代码或方法，请引用：

```bibtex
@article{apg_rag_2025,
  title={基于自适应规划与双级信息去噪的RAG多跳问答方法},
  author={},
  year={2025}
}
```

---

## 许可证

本项目仅供学术研究使用。

---

## 联系方式

如有问题或建议，欢迎提交Issue。
