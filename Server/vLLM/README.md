# vLLM服务启动脚本

本目录包含vLLM服务的启动脚本，支持从统一的YAML配置文件读取默认配置，并在各个启动脚本中覆盖特定参数。

## 文件说明

- `config.yaml`: 公用的配置文件，包含模型路径映射、服务器默认配置、GPU配置和引擎配置
- `start.sh`: 启动脚本示例（启动qwen2.5-0.5b模型）
- `start_qwen2.5-7b.sh`: 启动不同模型的示例脚本

## 使用方法

### 1. 配置config.yaml

编辑 `config.yaml` 文件，设置：
- `model_paths`: 模型路径映射
- `server`: 服务器默认配置（host, port, api_key）
- `gpu_ids`: 默认GPU ID
- `engine`: vLLM引擎默认配置

### 2. 创建启动脚本

复制 `start.sh` 或 `start_qwen2.5-7b.sh` 作为模板，修改以下特殊参数：

```bash
# 模型名称（从model_paths映射）或直接指定模型路径
MODEL="qwen2.5-0.5b"  # 或直接指定路径，如: MODEL="/path/to/model"

# 服务端口（如果未设置，将从yaml读取默认值）
PORT=9080

# GPU ID（如果未设置，将从yaml读取默认值）
GPU_IDS="2"

# Tensor并行大小（如果未设置，将从yaml读取默认值）
TENSOR_PARALLEL_SIZE=1
```

### 3. 启动服务

```bash
# 赋予执行权限
chmod +x start.sh

# 启动服务
./start.sh
```

## 配置优先级

脚本中的配置会覆盖yaml中的配置：
1. **脚本中的配置**（最高优先级）：MODEL, PORT, GPU_IDS, TENSOR_PARALLEL_SIZE
2. **yaml中的配置**（默认值）：其他所有配置

## 特殊参数说明

以下参数可以在各个启动脚本中自定义，会覆盖yaml中的配置：

- `MODEL`: 模型名称（从model_paths映射）或直接指定模型路径
- `PORT`: 服务端口
- `GPU_IDS`: GPU ID（字符串格式，如 "2" 或 "0,1"）
- `TENSOR_PARALLEL_SIZE`: Tensor并行大小

其他配置（如gpu_memory_utilization、max_num_seqs等）统一从yaml文件读取。

## 示例

### 启动qwen2.5-0.5b模型（使用yaml默认配置）

```bash
./start.sh
```

### 启动qwen2.5-7b模型（自定义端口和GPU）

```bash
./start_qwen2.5-7b.sh
```

### 创建新的启动脚本

1. 复制现有脚本：`cp start.sh start_my_model.sh`
2. 修改特殊参数部分
3. 赋予执行权限：`chmod +x start_my_model.sh`
4. 运行：`./start_my_model.sh`

