#!/bin/bash
# 启动Qwen2.5-7B模型服务示例
# 从config.yaml读取默认配置，脚本中的配置会覆盖yaml中的配置

# ============================================
# 特殊参数配置（覆盖yaml中的配置）
# ============================================

#   qwen2.5-0.5b: "/root/mount/Models/Qwen/Qwen2.5-0.5B-Instruct"
#   qwen2.5-1.5b: "/root/mount/Models/Qwen/Qwen2.5-1.5B-Instruct"
#   qwen2.5-3b: "/root/mount/Models/Qwen/Qwen2.5-3B-Instruct"
#   qwen2.5-7b: "/root/mount/Models/Qwen/Qwen2.5-7B-Instruct"
#   qwen2.5-3b-plan-v1: "/root/mount/llama_factory_lab/APG_RAG_Train/planing_module/saves/Qwen2.5-3B-Instruct/output/train_plan-v1"
#   qwen2.5-3b-plan-v2: "/root/mount/llama_factory_lab/APG_RAG_Train/planing_module/saves/Qwen2.5-3B-Instruct/output/train_plan-v2"
#   qwen2.5-3b-reason-v1: "/root/mount/llama_factory_lab/APG_RAG_Train/reasoning_module/saves/Qwen2.5-3B-Instruct/output/train_reason_v1"
#   qwen2.5-3b-reason-v2: "/root/mount/llama_factory_lab/APG_RAG_Train/reasoning_module/saves/Qwen2.5-3B-Instruct/output/train_reason_v2"
#   qwen2.5-3b-reason-answer: "/root/mount/llama_factory_lab/APG_RAG_Train/reasoning_Answer_Conclude/reason_answer_train/saves/Qwen2.5-3B-Instruct/output/reason_answer_v1"
#   qwen2.5-3b-reason-conclude: "/root/mount/llama_factory_lab/APG_RAG_Train/reasoning_Answer_Conclude/reason_conclude_train/saves/Qwen2.5-3B-Instruct/output/reason_conclude_v1"
#   qwen2.5-3b-reason-answer-v2: "/root/mount/llama_factory_lab/APG_RAG_Train/reasoning_Answer_Conclude/reason_answer_train/saves/Qwen2.5-3B-Instruct/output/reason_answer_v2"
#   qwen2.5-3b-reason-conclude-v2: "/root/mount/llama_factory_lab/APG_RAG_Train/reasoning_Answer_Conclude/reason_conclude_train/saves/Qwen2.5-3B-Instruct/output/reason_conclude_v2"
#   qwen2.5-3b-refiner-14k: "/root/mount/llama_factory_lab/APG_RAG_Train/refine_module/saves/Qwen2.5-3B-Instruct/output/train_refiner-14k"
#   qwen2.5-3b-plan-enhanced: "/root/mount/llama_factory_lab/APG_RAG_Train/planing_module/saves/Qwen2.5-3B-Instruct/output/train_plan_enhanced"

#   qwen2.5-3b-reason-answer-grpo: "/root/mount/ReasoningRAG/GRPO/myGRPO_new/训练结果/nq+musique中等数据集-em/reason_answer_checkpoints/step_2400" 
#   qwen2.5-3b-reason-answer-sft: "/root/mount/llama_factory_lab/APG_RAG_Train/reasoning_module_sft_before_grpo/saves/Qwen2.5-3B-Instruct/output/train_answer_befor_grpo_hard"  

#   llama3-8b-instruct-refiner-14k: "/root/mount/llama_factory_lab/APG_RAG_Train/refine_module/saves/Llama-3-8B-Instruct/output/refiner-14k"
#   llama3-8b-instruct: "/root/mount/Models/Llama-3-8B-Instruct_ms"

# MODEL=qwen2.5-3b-plan-v2
# PORT=9718
# GPU_IDS="1"

# MODEL=qwen2.5-3b-reason-answer
# PORT=9719
# GPU_IDS="2"

MODEL=qwen2.5-3b-reason-conclude
PORT=9720
GPU_IDS="3"

# MODEL=qwen2.5-3b-refiner-14k
# PORT=9721
# GPU_IDS="3"

# ============================================
# 从yaml文件读取配置（以下代码与start.sh相同）
# ============================================
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
CONFIG_FILE="${SCRIPT_DIR}/config.yaml"

if [ ! -f "$CONFIG_FILE" ]; then
    echo "错误: 配置文件不存在: $CONFIG_FILE"
    exit 1
fi

# 使用python解析yaml文件
read_config() {
    python3 << EOF
import yaml
import sys
import json
import base64

try:
    with open('$CONFIG_FILE', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 读取服务器配置
    server = config.get('server', {})
    host = server.get('host', '0.0.0.0')
    port = server.get('port', 9080)
    api_key = server.get('api_key', 'EMPTY')
    
    # 读取GPU配置
    gpu_ids = config.get('gpu_ids', [2])
    if isinstance(gpu_ids, list):
        gpu_ids_str = ','.join(map(str, gpu_ids))
    else:
        gpu_ids_str = str(gpu_ids)
    
    # 读取引擎配置
    engine = config.get('engine', {})
    tensor_parallel_size = engine.get('tensor_parallel_size', 1)
    gpu_memory_utilization = engine.get('gpu_memory_utilization', 0.85)
    max_model_len = engine.get('max_model_len', 0)
    trust_remote_code = engine.get('trust_remote_code', True)
    enforce_eager = engine.get('enforce_eager', False)
    max_num_seqs = engine.get('max_num_seqs', 256)
    max_num_batched_tokens = engine.get('max_num_batched_tokens', 40960)
    
    # 读取模型路径映射
    model_paths = config.get('model_paths', {})
    
    # 输出配置（使用环境变量方式传递）
    print(f"export VLLM_HOST={host}")
    print(f"export VLLM_PORT_DEFAULT={port}")
    print(f"export VLLM_API_KEY={api_key}")
    print(f"export VLLM_GPU_IDS_DEFAULT={gpu_ids_str}")
    print(f"export VLLM_TENSOR_PARALLEL_SIZE_DEFAULT={tensor_parallel_size}")
    print(f"export VLLM_GPU_MEMORY_UTILIZATION={gpu_memory_utilization}")
    print(f"export VLLM_MAX_MODEL_LEN={max_model_len}")
    print(f"export VLLM_TRUST_REMOTE_CODE={trust_remote_code}")
    print(f"export VLLM_ENFORCE_EAGER={enforce_eager}")
    print(f"export VLLM_MAX_NUM_SEQS={max_num_seqs}")
    print(f"export VLLM_MAX_NUM_BATCHED_TOKENS={max_num_batched_tokens}")
    
    # 输出模型路径映射为JSON（使用base64编码避免引号问题）
    model_paths_json = json.dumps(model_paths)
    model_paths_b64 = base64.b64encode(model_paths_json.encode('utf-8')).decode('utf-8')
    print(f'export VLLM_MODEL_PATHS_B64="{model_paths_b64}"')
    
except Exception as e:
    print(f"错误: 无法读取配置文件: {e}", file=sys.stderr)
    sys.exit(1)
EOF
}

# 执行配置读取并设置环境变量
eval $(read_config)

# 确定模型路径
if [ -f "$MODEL" ] || [ -d "$MODEL" ]; then
    # MODEL是直接路径
    MODEL_PATH="$MODEL"
else
    # MODEL是模型名称，从映射中查找
    MODEL_PATH=$(python3 << PYEOF
import json
import sys
import base64
model_paths_b64 = "$VLLM_MODEL_PATHS_B64"
model_paths_json = base64.b64decode(model_paths_b64).decode('utf-8')
model_paths = json.loads(model_paths_json)
model_name = '$MODEL'
if model_name in model_paths:
    print(model_paths[model_name])
else:
    print('', file=sys.stderr)
    sys.exit(1)
PYEOF
)
    
    if [ -z "$MODEL_PATH" ]; then
        echo "错误: 未找到模型 '$MODEL' 的路径映射"
        echo "请在config.yaml的model_paths中添加该模型的路径，或直接指定MODEL为完整路径"
        exit 1
    fi
fi

# 应用脚本中的覆盖配置（脚本中的配置优先）
if [ -z "$PORT" ]; then
    PORT="$VLLM_PORT_DEFAULT"
fi

if [ -z "$GPU_IDS" ]; then
    VLLM_GPU_IDS="$VLLM_GPU_IDS_DEFAULT"
else
    VLLM_GPU_IDS="$GPU_IDS"
fi

if [ -z "$TENSOR_PARALLEL_SIZE" ]; then
    TENSOR_PARALLEL_SIZE="$VLLM_TENSOR_PARALLEL_SIZE_DEFAULT"
fi

# 设置GPU可见性
export CUDA_VISIBLE_DEVICES="$VLLM_GPU_IDS"

# 显示启动信息
echo "=========================================="
echo "启动vLLM OpenAI兼容API服务器"
echo "=========================================="
echo "模型: $MODEL"
echo "模型路径（同时也是调用名称）: $MODEL_PATH"
echo "服务地址: http://${VLLM_HOST}:${PORT}"
echo "使用GPU: $VLLM_GPU_IDS"
echo "Tensor Parallel Size: $TENSOR_PARALLEL_SIZE"
echo "GPU Memory Utilization: $VLLM_GPU_MEMORY_UTILIZATION"
echo "=========================================="
echo ""

# 构建vLLM serve命令（模型路径作为位置参数）
CMD_ARGS=(
    "$MODEL_PATH"
    --host "$VLLM_HOST"
    --port "$PORT"
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION"
    --max-num-seqs "$VLLM_MAX_NUM_SEQS"
    --max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS"
)

# 添加可选参数
if [ "$VLLM_MAX_MODEL_LEN" -gt 0 ]; then
    CMD_ARGS+=(--max-model-len "$VLLM_MAX_MODEL_LEN")
fi

if [ "$VLLM_TRUST_REMOTE_CODE" = "True" ] || [ "$VLLM_TRUST_REMOTE_CODE" = "true" ]; then
    CMD_ARGS+=(--trust-remote-code)
fi

if [ "$VLLM_ENFORCE_EAGER" = "True" ] || [ "$VLLM_ENFORCE_EAGER" = "true" ]; then
    CMD_ARGS+=(--enforce-eager)
fi

# 启动vLLM服务
vllm serve "${CMD_ARGS[@]}"

