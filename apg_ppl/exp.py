import sys

sys.path.append("/root/mount/ReasoningRAG/APG_RAG")

from pathlib import Path
import json
import os
import asyncio
import time
from dotenv import load_dotenv

from flashrag.config import Config
from flashrag.utils import get_dataset
from flashrag.prompt.base_prompt import OpenAI_API_PromptTemplate
from apg_ppl.src.pipeline.ppl import APGPipeline
from apg_ppl.src.pipeline.ppl_simple import APGPipeline_Simple
import datetime

# 配置
ROOT = Path("/root/mount/ReasoningRAG/APG_RAG/apg_ppl")
YAML_CONFIG_PATH = ROOT / "my_config.yaml"
ENV_CONFIG_PATH = ROOT / ".env"

# 数据集配置列表：[(dataset_dir, split_list), ...]
DATASET_CONFIGS = [
    # (Path("/root/mount/ReasoningRAG/APG_RAG/dataset/100sample"), ["2wikimultihopqa_dev_sample_100"]),
    # (Path("/root/mount/ReasoningRAG/APG_RAG/dataset/100sample"), ["complex_web_questions_test_sample_100"]),
    # (Path("/root/mount/ReasoningRAG/APG_RAG/dataset/100sample"), ["musique_dev_sample_100"]),
    (
        Path("/root/mount/ReasoningRAG/APG_RAG/dataset/hotpotqa_sample"),
        ["dev_sample_200"],
    ),
    # (Path("/root/mount/ReasoningRAG/APG_RAG/dataset/datasets/hotpotqa"), ["dev"]),
    # (Path("/root/mount/ReasoningRAG/APG_RAG/dataset/datasets/bamboogle"), ["test"]),
    # (Path("/root/mount/ReasoningRAG/APG_RAG/dataset/datasets/complex_web_questions"), ["test"]),
    # (Path("/root/mount/ReasoningRAG/APG_RAG/dataset/datasets/2wikimultihopqa"), ["dev"]),
    # (Path("/root/mount/ReasoningRAG/APG_RAG/dataset/datasets/musique"), ["dev"]),
]

# 保持兼容性：默认使用第一个配置
DATASET_DIR = DATASET_CONFIGS[0][0]
DATASET_SPLIT = DATASET_CONFIGS[0][1]

SAVE_DIR_PATH = ROOT / "output"

# 用当前时间作为实验名称的一部分
time_str = datetime.datetime.now().strftime("%m-%d-%H-%M-%S")
SUFFIX = "-200样本-baseline-qwenflash"
 
EXP_SAVE_NOTE = time_str + f"_APG_{DATASET_DIR.name}" + SUFFIX

# 开始下标
START_INDEX = 0

# wiki检索连接参数
WIKI_URL = "10.1.20.200"
WIKI_PORT = 5510

# 句子rank连接参数
SENT_RANK_URL = "http://localhost:8003"

# 检索参数
RETRIEVAL_TOPK = 10  # 默认10

# 是否启动句子级别过滤
USE_SENTENCE_FILTER = True  # True  False
SENTENCE_RESERVE_RATIO = 0.5  # 默认0.5
# SENTENCE_RANK_ALPHA = 0.8       # 旧版句子过滤-线性加权（保留回滚）
SENTENCE_RANK_RHO = 0.987  # 新版句子过滤-语义保真度阈值（越接近1越保守）

# 最大迭代次数
MAX_ITERATIONS = 8


def _get_bool_env(key: str, default: bool = True) -> bool:
    """将环境变量解析为布尔值，支持 true/false/1/0/yes/no 等形式。"""
    val = os.getenv(key)
    if val is None:
        return default
    val = val.strip().lower()
    if val in {"0", "false", "no", "off"}:
        return False
    if val in {"1", "true", "yes", "on"}:
        return True
    return default


def load_env_config(env_config_path):
    """从 .env 文件加载所有模型相关配置。

    - 基础默认模型：由 `MODEL` / `API_KEY` / `BASE_URL` 决定；
    - 各个子模型（规划 / 精炼 / 推理-问答 / 推理-总结）如果对应的
      `USE_xxx_MODEL` 为 false，则回退到基础默认模型的配置。
    """
    env_path = Path(env_config_path)
    if not env_path.exists():
        raise FileNotFoundError(f".env file not found at {env_path}")

    load_dotenv(env_path)

    # 基础默认配置（其它模型不开启时回退到这里）
    base_model = os.getenv("MODEL")
    base_api_key = os.getenv("API_KEY")
    base_base_url = os.getenv("BASE_URL")

    def _resolve_model(
        use_key: str, base_url_key: str, api_key_key: str, model_key: str
    ):
        """根据一组键读取模型配置，并根据 USE_ 标志控制是否启用。"""
        use_flag = _get_bool_env(use_key, default=True)
        model = os.getenv(model_key) or base_model
        api_key = os.getenv(api_key_key) or base_api_key
        base_url = os.getenv(base_url_key) or base_base_url

        # 如果显式关闭，则强制回退到基础默认模型
        if not use_flag:
            model = base_model
            api_key = base_api_key
            base_url = base_base_url

        return {
            use_key: use_flag,
            base_url_key: base_url,
            api_key_key: api_key,
            model_key: model,
        }

    env_config = {
        "MODEL": base_model,
        "API_KEY": base_api_key,
        "BASE_URL": base_base_url,
    }

    # 规划模型
    env_config.update(
        _resolve_model(
            "USE_PLAN_MODEL",
            "PLAN_BASE_URL",
            "PLAN_API_KEY",
            "PLAN_MODEL",
        )
    )
    # 推理-问答模型
    env_config.update(
        _resolve_model(
            "USE_REASON_ANSWER",
            "REASON_ANSWER_BASE_URL",
            "REASON_ANSWER_API_KEY",
            "REASON_ANSWER_MODEL",
        )
    )
    # 推理-总结模型
    env_config.update(
        _resolve_model(
            "USE_REASON_CONCLUDE",
            "REASON_CONCLUDE_BASE_URL",
            "REASON_CONCLUDE_API_KEY",
            "REASON_CONCLUDE_MODEL",
        )
    )
    # 精炼模型
    env_config.update(
        _resolve_model(
            "USE_REFINER_MODEL",
            "REFINER_MODEL_BASE_URL",
            "REFINER_MODEL_API_KEY",
            "REFINER_MODEL_MODEL",
        )
    )

    return env_config


def build_config(
    mode="test", yaml_config_path=None, env_config_path=None, upper_config_dict=None
):
    """
    根据实验要求构建 Config 对象。

    Args:
        mode: "test" 或 "exp"，分别对应测试模式和实验模式
        yaml_config_path: YAML配置文件路径
        env_config_path: .env 文件路径，如果提供则从中加载API配置
        upper_config_dict: 可选的额外配置字典，会覆盖base_args中相同键的配置

    Returns:
        config: Config对象
    """
    # 如果提供了env_config_path，从.env文件加载配置
    env_config = None
    if env_config_path is not None:
        env_config = load_env_config(env_config_path)

    # =================================================================================================================
    # 基础配置（两种模式共用）
    # =================================================================================================================

    base_args = {
        # 数据集配置
        "data_dir": str(DATASET_DIR.parent),  # 数据集父目录
        "dataset_name": DATASET_DIR.name,  # 数据集名称
        "split": DATASET_SPLIT,  # 数据集分割，如 ["test", "dev"]
        "random_sample": False,  # 是否随机采样
        "start_index": START_INDEX,  # 从第几个样本开始处理，默认0表示从第一个开始，前面的样本保留原数据不处理
        # 输出配置
        "save_dir": str(SAVE_DIR_PATH),  # 保存目录
        "save_note": EXP_SAVE_NOTE,  # 实验备注
        # 检索配置
        "retrieval_method": "api_dense",  # 检索方法：e5, bm25, dense, api_dense 等
        "retrieval_topk": RETRIEVAL_TOPK,  # 检索返回的top-k文档数
        "instruction": "query: ",  # 检索查询的指令前缀
        "retrieval_batch_size": 16,  # 检索批处理大小
        "retrieval_use_fp16": True,  # 是否使用fp16进行检索
        "retrieval_query_max_length": 128,  # 检索查询的最大长度
        "save_retrieval_cache": True,  # 是否保存检索缓存
        "use_retrieval_cache": False,  # 是否使用检索缓存
        "retrieval_cache_path": None,  # 检索缓存路径+
        # 语料库和索引配置（占位符，需要根据实际情况填写）
        # 注意：如果retrieval_method是api_dense，这些字段可以为空字符串
        "corpus_path": "PLACEHOLDER_CORPUS_PATH",  # 语料库路径，如 "/path/to/corpus.jsonl"
        "index_path": "PLACEHOLDER_INDEX_PATH",  # 索引路径，如 "/path/to/index.index"
        "faiss_gpu": False,  # 是否使用GPU加载faiss索引
        # API Dense Retriever配置（仅当retrieval_method为api_dense时需要）
        "api_host": WIKI_URL,  # API服务地址 0.0.0.0  10.1.20.200
        "api_port": WIKI_PORT,  # API服务端口
        "api_timeout": 360,  # 请求超时时间（秒）
        "api_base_url": None,  # 完整的API基础URL（可选，如果提供则忽略host和port）
        # 生成器配置
        "framework": "openai",  # 生成框架：hf, vllm, fschat, openai
        "generator_model": "none",  # 生成模型名称或路径
        "generator_batch_size": 8,  # 生成批处理大小
        "generator_max_input_len": 40960,  # 生成器的最大输入长度
        "generation_params": {  # 生成参数
            "do_sample": False,
            "max_tokens": 1024,
            "temperature": None,
            "top_p": None,
        },
        "use_fid": False,  # 是否使用FiD（Fusion-in-Decoder）
        # OpenAI设置（如果使用OpenAI框架）
        "openai_setting": {
            "api_key": None,  # 如果为None，将从环境变量OPENAI_API_KEY读取
            "base_url": None,  # API基础URL，如果为None则使用默认
            "api_type": None,  # API类型，如"azure"或None
        },
        # 评估配置
        "metrics": ["em", "f1", "acc", "precision", "recall"],  # 评估指标
        "metric_setting": {
            "retrieval_recall_topk": 5,  # 检索召回率的topk
        },
        "save_metric_score": True,  # 是否保存评估分数
        # 其他配置
        "device": "cuda",  # 设备：cuda或cpu
        "gpu_id": "0",  # GPU ID，如 "0" 或 "0,1"
        "seed": 2024,  # 随机种子
        "save_intermediate_data": True,  # 是否保存中间数据
        "test_sample_num": None,  # 测试样本数量，None表示使用全部
        # 默认迭代次数
        "max_iterations": 8,
        # 句子过滤排序配置
        "sentence_reserve_ratio": SENTENCE_RESERVE_RATIO,
        # "sentence_rank_alpha": SENTENCE_RANK_ALPHA,  # 旧版线性加权
        "sentence_rank_rho": SENTENCE_RANK_RHO,  # 新版正交保真度
        "sentence_rank_max_context_words": 100,
        # 句子重排序服务配置（可选）
        # 如果设置了 sentence_rerank_service_url，将使用服务模式连接远程服务
        # 否则使用本地模式（直接初始化 SentenceRerankTool）
        "use_sentence_filter": USE_SENTENCE_FILTER,
        "sentence_rerank_service_url": SENT_RANK_URL,  # 例如: "http://localhost:8001" 或 "http://192.168.1.100:8001"
        "sentence_rerank_service_timeout": 300.0,  # 服务请求超时时间（秒）
    }

    # =================================================================================================================
    # 特定配置
    # =================================================================================================================

    if mode == "test":
        # test 模式：使用小数据集和较小的 batch size
        test_args = {
            "pipeline_batch_size": 1,  # apg_ppl专用，控制并行处理的样本数量
            "test_sample_num": 10,  # 测试时只使用10个样本
            "corpus_path": "PLACEHOLDER_DEBUG_CORPUS_PATH",  # 调试用的小语料库
            "index_path": "PLACEHOLDER_DEBUG_INDEX_PATH",  # 调试用的小索引
        }
        base_args.update(test_args)
    elif mode == "exp":
        # exp 模式：使用完整数据集和较大的 batch size
        exp_args = {
            "pipeline_batch_size": 10,  # apg_ppl专用，控制并行处理的样本数量
            "test_sample_num": 1000,  # 使用样本数量
            "random_sample": True,  # 随机采样
            "corpus_path": "PLACEHOLDER_FULL_CORPUS_PATH",
            "index_path": "PLACEHOLDER_FULL_INDEX_PATH",
        }
        base_args.update(exp_args)
    else:
        raise ValueError(f"Invalid mode: {mode}. Must be 'test' or 'exp'")

    # 如果retrieval_method是api_dense，确保api相关配置存在
    if base_args.get("retrieval_method") == "api_dense":

        # 如果corpus_path和index_path是占位符，设置为空字符串（api_dense不需要这些）
        if "PLACEHOLDER" in str(base_args.get("corpus_path", "")):
            base_args["corpus_path"] = ""
        if "PLACEHOLDER" in str(base_args.get("index_path", "")):
            base_args["index_path"] = ""

        # 确保相关配置存在，不存在就报错
        required_api_keys = ["api_host", "api_port", "api_timeout"]
        for key in required_api_keys:
            if key not in base_args:
                raise KeyError(
                    f"API dense retrieval requires key '{key}' in config (missing: {key})"
                )

    # 如果从.env文件加载了配置，更新openai_setting和generator_model
    if env_config is not None:
        if env_config.get("MODEL"):
            base_args["generator_model"] = env_config["MODEL"]
        if env_config.get("API_KEY"):
            base_args["openai_setting"]["api_key"] = env_config["API_KEY"]
        if env_config.get("BASE_URL"):
            base_args["openai_setting"]["base_url"] = env_config["BASE_URL"]

        # 将全部 env 配置挂到 config 中，方便后续在 APGPipeline 里按角色构造不同模型
        base_args["env_config"] = env_config

    # 如果提供了upper_config_dict（用于更加灵活的配置），覆盖base_args中相同键的配置
    if upper_config_dict is not None:
        base_args.update(upper_config_dict)

    # 使用yaml_config_path（如果提供），否则使用默认的CONFIG_PATH
    config_path = (
        yaml_config_path if yaml_config_path is not None else str(YAML_CONFIG_PATH)
    )

    # 基础为yaml配置文件，在其上覆盖自己的配置base_args
    return Config(config_path, base_args)


def save_dataset(dataset, output_path: Path, format="json"):
    """
    保存数据集结果到指定路径。

    Args:
        dataset: FlashRAG Dataset对象
        output_path: 输出文件路径
        format: 保存格式，"json" 或 "jsonl"，默认为 "json"
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if format == "json":
        # 使用dataset自带的save方法（JSON格式）
        dataset.save(str(output_path))
    elif format == "jsonl":
        # 手动实现JSONL格式保存
        def convert_to_float(d):
            """将numpy类型转换为Python原生类型"""
            import numpy as np

            result = {}
            for k, v in d.items():
                if isinstance(v, dict):
                    result[k] = convert_to_float(v)
                elif isinstance(v, (list, tuple)):
                    result[k] = [
                        (
                            convert_to_float(item)
                            if isinstance(item, dict)
                            else (item.item() if isinstance(item, np.generic) else item)
                        )
                        for item in v
                    ]
                else:
                    result[k] = v.item() if isinstance(v, np.generic) else v
            return result

        with open(output_path, "w", encoding="utf-8") as f:
            for item in dataset.data:
                item_dict = item.to_dict()
                item_dict = convert_to_float(item_dict)
                f.write(json.dumps(item_dict, ensure_ascii=False) + "\n")
    else:
        raise ValueError(f"Unsupported format: {format}. Must be 'json' or 'jsonl'")

    print(f"Results saved to: {output_path} (format: {format})")


# ============================================================================
# 共用部分：配置构建、数据集加载、Pipeline初始化
# ============================================================================


def _prepare_pipeline(
    mode: str,
    max_iterations: int,
    yaml_config_path: Path = None,
    env_config_path: Path = None,
    upper_config_dict: dict = None,
):
    """
    准备配置、数据集和Pipeline（同步和异步共用）。

    Returns:
        tuple: (config, test_data, pipeline)
    """
    # 构建配置
    config = build_config(
        mode=mode,
        yaml_config_path=yaml_config_path,
        env_config_path=env_config_path,
        upper_config_dict=upper_config_dict,
    )

    # 加载数据集
    print("Loading dataset...")
    all_split = get_dataset(config)

    # 获取测试数据集（根据split配置的第一个分割）
    split_name = config["split"][0] if config["split"] else "test"
    if split_name not in all_split or all_split[split_name] is None:
        raise ValueError(
            f"Dataset split '{split_name}' not found or is None. Available splits: {list(all_split.keys())}"
        )
    test_data = all_split[split_name]

    print(f"Loaded {len(test_data)} samples from '{split_name}' split")

    # 过滤数据，只保留 id、question、golden_answers、output 这几个键
    from flashrag.dataset import Dataset, Item

    filtered_data = []
    for item in test_data.data:
        filtered_item_dict = {
            "id": item.id,
            "question": item.question,
            "golden_answers": item.golden_answers,
            "output": item.output,
        }
        filtered_data.append(Item(filtered_item_dict))
    test_data = Dataset(config=test_data.config, data=filtered_data)
    print(
        f"Filtered dataset to {len(test_data)} samples (keeping only id, question, golden_answers, output)"
    )

    # 创建APG Pipeline
    print("Initializing APG Pipeline...")
    # 如果framework是openai，需要显式初始化OpenAI_API_PromptTemplate
    prompt_template = None
    if config.get("framework") == "openai":
        prompt_template = OpenAI_API_PromptTemplate(config)
        print("Using OpenAI_API_PromptTemplate for OpenAI framework")

    config["max_iterations"] = max_iterations

    # 完整版本  带有句子过滤与去噪
    # pipeline = APGPipeline(
    #     config, prompt_template=prompt_template, max_iterations=max_iterations
    # )

    # Simple 简单版本  带有句子过滤，有去噪但是不是用微调的模型
    pipeline = APGPipeline_Simple(
        config, prompt_template=prompt_template, max_iterations=max_iterations
    )

    return config, test_data, pipeline


# ============================================================================
# 同步版本：使用 run_serial（纯同步）
# ============================================================================


def main(
    mode="test",
    max_iterations=5,
    yaml_config_path=None,
    env_config_path=None,
    upper_config_dict=None,
):
    """
    执行APG Pipeline实验（同步版本）。

    Args:
        mode: "test" 或 "exp"，分别对应测试模式和实验模式
        max_iterations: APG Pipeline的最大迭代次数，默认为5
        yaml_config_path: YAML配置文件路径，如果为None则使用默认路径
        env_config_path: .env 文件路径，如果为None则不加载
        upper_config_dict: 可选的额外配置字典，会覆盖build_config中相同键的配置
    """
    print(f"Starting APG Pipeline experiment in {mode} mode (SYNC)...")

    # 准备配置、数据集和Pipeline
    config, test_data, pipeline = _prepare_pipeline(
        mode=mode,
        max_iterations=max_iterations,
        yaml_config_path=yaml_config_path,
        env_config_path=env_config_path,
        upper_config_dict=upper_config_dict,
    )

    # 运行Pipeline（同步版本）
    print("Running APG Pipeline (sync)...")
    result = pipeline.run_serial(test_data, do_eval=True)

    print("Experiment completed (sync)!")


# ============================================================================
# 异步版本：使用 run_async（完全异步）
# ============================================================================


async def main_async(
    mode="test",
    max_iterations=5,
    yaml_config_path=None,
    env_config_path=None,
    upper_config_dict=None,
):
    """
    执行APG Pipeline实验（异步版本）。

    Args:
        mode: "test" 或 "exp"，分别对应测试模式和实验模式
        max_iterations: APG Pipeline的最大迭代次数，默认为5
        yaml_config_path: YAML配置文件路径，如果为None则使用默认路径
        env_config_path: .env 文件路径，如果为None则不加载
        upper_config_dict: 可选的额外配置字典，会覆盖build_config中相同键的配置
    """
    print(f"Starting APG Pipeline experiment in {mode} mode (ASYNC)...")

    # 准备配置、数据集和Pipeline（这部分是同步的，但很快）
    config, test_data, pipeline = _prepare_pipeline(
        mode=mode,
        max_iterations=max_iterations,
        yaml_config_path=yaml_config_path,
        env_config_path=env_config_path,
        upper_config_dict=upper_config_dict,
    )

    # 运行Pipeline（异步版本）
    print("Running APG Pipeline (async)...")
    result = await pipeline.run_async(test_data, do_eval=True)

    print("Experiment completed (async)!")


# 一般实验
if __name__ == "__main__":
    # ========================================================================
    # 配置参数
    # ========================================================================
    MODE = "exp"  # "mode == "test"" 或 "mode == "exp""
    USE_ASYNC = True  # True: 使用异步版本, False: 使用同步版本

    # ========================================================================
    # 执行实验（循环执行多个数据集）
    # ========================================================================
    start_time = time.time()

    # 循环执行每个数据集配置
    for idx, (dataset_dir, dataset_split) in enumerate(DATASET_CONFIGS):
        print(f"\n{'='*80}")
        print(
            f"Processing dataset {idx+1}/{len(DATASET_CONFIGS)}: {dataset_dir.name} - {dataset_split[0]}"
        )
        print(f"{'='*80}\n")

        # 更新全局变量
        DATASET_DIR = dataset_dir
        DATASET_SPLIT = dataset_split
        EXP_SAVE_NOTE = time_str + f"_APG_{DATASET_DIR.name}" + SUFFIX

        if USE_ASYNC:
            # 异步版本：使用 asyncio.run 启动
            asyncio.run(
                main_async(
                    mode=MODE,
                    max_iterations=MAX_ITERATIONS,
                    yaml_config_path=YAML_CONFIG_PATH,
                    env_config_path=ENV_CONFIG_PATH,
                    upper_config_dict=None,
                )
            )
        else:
            # 同步版本：直接调用
            main(
                mode=MODE,
                max_iterations=MAX_ITERATIONS,
                yaml_config_path=YAML_CONFIG_PATH,
                env_config_path=ENV_CONFIG_PATH,
                upper_config_dict=None,
            )

    end_time = time.time()
    # 输出为小时+分钟+秒
    elapsed = end_time - start_time
    hours = int(elapsed // 3600)
    minutes = int((elapsed % 3600) // 60)
    seconds = int(elapsed % 60)
    print(f"\n{'='*80}")
    print(f"All datasets completed! Total time taken: {hours}h {minutes}m {seconds}s")
    print(f"{'='*80}\n")
