import os
import time
import subprocess
import random
import pynvml
import socket
from typing import Dict

# ============================================
# 可自定义参数配置
# ============================================
MAX_OCCUPIED_GPUS = 1  # 最大占用显卡数量
PREFERRED_GPU_IDS = [
    0,
    1,
    2,
    3,
]  # 优先/限定占用的 GPU ID 列表，例如 [5, 6, 7]。若为空则扫描所有显卡
CHECK_INTERVAL = 60  # 检查间隔（秒）
FREE_MEM_THRESHOLD_GB = 23  # 空闲显存阈值 (GB)，超过此值认为显卡为空闲
MODEL_PATH = "/root/mount/Models/Qwen/Qwen2.5-3B-Instruct"  # 使用的模型路径
GPU_MEMORY_UTIL = 0.8  # vLLM 显存占用率
API_KEY = "sk-254368"  # API 密钥
STRESS_SCRIPT_PATH = (
    "/root/mount/ReasoningRAG/APG_RAG/Server/temp_run_gpu/run_gpu_stress.py"
)
# ============================================

# 用于追踪已占用的显卡及其对应的进程
# 结构: {gpu_id: {"vllm_proc": Popen, "stress_proc": Popen, "port": int}}
occupied_gpus: Dict[int, dict] = {}


def is_port_in_use(port: int) -> bool:
    """检查端口是否被占用"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def get_random_free_port() -> int:
    """获取一个随机的空闲端口"""
    for _ in range(100):
        port = random.randint(10000, 30000)
        if not is_port_in_use(port):
            return port
    raise RuntimeWarning("无法找到可用的随机端口")


def get_free_gpus():
    """获取当前空闲显存大于阈值的显卡 ID 列表"""
    free_gpus = []
    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()

        # 确定要扫描的 GPU 列表
        target_gpus = PREFERRED_GPU_IDS if PREFERRED_GPU_IDS else range(device_count)

        for i in target_gpus:
            # 确保 ID 有效
            if i >= device_count:
                continue

            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            free_gb = info.free / (1024**3)
            # 如果显存空闲大于阈值，且该卡尚未被本脚本占用
            if free_gb > FREE_MEM_THRESHOLD_GB and i not in occupied_gpus:
                free_gpus.append(i)
        pynvml.nvmlShutdown()
    except Exception as e:
        print(f"[错误] 获取 GPU 信息失败: {e}")
    return free_gpus


def start_occupy(gpu_id: int):
    """在指定的 GPU 上启动 vLLM 和压力测试"""
    try:
        port = get_random_free_port()
    except RuntimeWarning as e:
        print(f"[警告] 显卡 {gpu_id}: {e}")
        return

    print(f"--- 尝试占用显卡 {gpu_id} (端口: {port}) ---")

    # 1. 启动 vLLM 服务
    # 设置环境变量 CUDA_VISIBLE_DEVICES 限制 vLLM 只使用这一张卡
    vllm_env = os.environ.copy()
    vllm_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    vllm_cmd = [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL_PATH,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTIL),
        "--api-key",
        API_KEY,
        "--trust-remote-code",
        "--max-model-len",
        "4096",  # 限制长度以减少初始化时间
    ]

    # 将输出重定向到 /dev/null 以保持控制台整洁
    vllm_proc = subprocess.Popen(
        vllm_cmd, env=vllm_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    # 2. 等待 vLLM 启动 (vLLM 启动较慢，这里简单等待 45 秒，或者可以循环检查端口)
    print(f"等待 vLLM 在显卡 {gpu_id} 上初始化...")
    time.sleep(45)

    # 3. 启动压力测试脚本
    stress_env = os.environ.copy()
    stress_env["VLLM_HOST"] = "127.0.0.1"
    stress_env["VLLM_PORT"] = str(port)
    stress_env["VLLM_API_KEY"] = API_KEY
    stress_env["VLLM_MODEL"] = MODEL_PATH

    stress_proc = subprocess.Popen(
        ["python3", STRESS_SCRIPT_PATH],
        env=stress_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    occupied_gpus[gpu_id] = {
        "vllm_proc": vllm_proc,
        "stress_proc": stress_proc,
        "port": port,
    }
    print(f"成功在显卡 {gpu_id} 上启动占用任务。")


def main():
    print("========================================")
    print("GPU 自动占用程序已启动")
    print(f"目标最大占用数: {MAX_OCCUPIED_GPUS}")
    if PREFERRED_GPU_IDS:
        print(f"限定占用 GPU ID: {PREFERRED_GPU_IDS}")
    print(f"检测间隔: {CHECK_INTERVAL}s")
    print("========================================")

    try:
        while True:
            # 打印当前已占用的显卡
            current_ids = sorted(list(occupied_gpus.keys()))
            print(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 当前已成功占用显卡 ID: {current_ids}"
            )

            # 检查是否达到最大占用数
            if len(occupied_gpus) >= MAX_OCCUPIED_GPUS:
                print(f"已达到预设最大占用量 ({MAX_OCCUPIED_GPUS})，进入维持状态...")
                while True:
                    # 可以在这里增加对子进程存活的检查，如果挂了可以重新启动
                    time.sleep(3600)

            # 查找空闲显卡
            free_gpus = get_free_gpus()

            if not free_gpus:
                # print("未发现满足条件的空闲显卡。")
                pass
            else:
                for gpu_id in free_gpus:
                    if len(occupied_gpus) < MAX_OCCUPIED_GPUS:
                        start_occupy(gpu_id)
                    else:
                        break

            time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:
        print("\n接收到停止信号，正在清理进程...")
        for gpu_id, info in occupied_gpus.items():
            print(f"停止显卡 {gpu_id} 上的任务...")
            info["stress_proc"].terminate()
            info["vllm_proc"].terminate()
        print("所有占用进程已尝试关闭。")


if __name__ == "__main__":
    main()
