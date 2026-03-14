import os
import importlib
from transformers import AutoConfig
from flashrag.dataset.dataset import Dataset


def get_dataset(config):
    """Load dataset from config."""
    # config["dataset_path"]给到数据集的文件夹 然后会根据config["split"]提供的分割名称来加载相应的Dataset实例
    dataset_path = config["dataset_path"]
    all_split = config["split"]

    # 创建一个字典 split_dict 其中的键是 all_split 列表中的分割名称（如 "train"、"test" 等） 初始值设为 None
    split_dict = {split: None for split in all_split}

    for split in all_split:
        split_path = os.path.join(dataset_path, f"{split}.jsonl")
        if not os.path.exists(split_path):
            print(f"{split} file not exists!")
            continue
        
        # 设置split_dict对应键的值为Dataset实例
        if config["test_sample_num"]:
            split_dict[split] = Dataset(
                config,
                split_path,
                sample_num=config[
                    "test_sample_num"
                ],  # 需要测试的样本数 未设置时默认所用样本用于测试
                random_sample=config["random_sample"],  # 是否随机抽样
            )
        else:
            # config["test_sample_num"]为None的话就加载全部
            split_dict[split] = Dataset(config, split_path)
            

    return split_dict


def get_generator(config, **params):
    """
    根据配置信息自动选择生成器类别

    config:配置信息的字典
    params:额外的关键字参数
    """
    # 使用 importlib.import_module 动态导入 flashrag.generator 模块，然后使用 getattr 获取该模块中的 VLLMGenerator 类，并创建其实例
    if config["framework"] == "vllm":
        return getattr(importlib.import_module("flashrag.generator"), "VLLMGenerator")(
            config, **params
        )
    elif config["framework"] == "fschat":
        return getattr(
            importlib.import_module("flashrag.generator"), "FastChatGenerator"
        )(config, **params)
    elif config["framework"] == "hf":
        model_config = AutoConfig.from_pretrained(config["generator_model_path"])
        arch = model_config.architectures[0]
        if "t5" in arch.lower() or "bart" in arch.lower():
            return getattr(
                importlib.import_module("flashrag.generator"), "EncoderDecoderGenerator"
            )(config, **params)
        else:
            return getattr(
                importlib.import_module("flashrag.generator"), "HFCausalLMGenerator"
            )(config, **params)
    elif config["framework"] == "openai":
        return getattr(
            importlib.import_module("flashrag.generator"), "OpenaiGenerator"
        )(config, **params)
    else:
        raise NotImplementedError


def get_retriever(config):
    r"""根据配置信息中的检索方法自动选择检索器类别

    Args:
        config (dict): 配置字典，其中应包含 'retrieval_method' 键

    Returns:
        Retriever: 检索器实例 稀疏或密集检索器
    """
    if config["retrieval_method"] == "bm25":
        return getattr(importlib.import_module("flashrag.retriever.base_retriever"), "BM25Retriever")(
            config
        )
    elif config["retrieval_method"] == "dense":
        return getattr(importlib.import_module("flashrag.retriever.base_retriever"), "DenseRetriever")(
            config
        )
    elif config["retrieval_method"] == "api_dense":
        return getattr(importlib.import_module("flashrag.retriever.api_dense_retriever"), "API_DenseRetriever")(
            config
        )
    


def get_reranker(config):
    model_path = config["rerank_model_path"]
    # get model config
    model_config = AutoConfig.from_pretrained(model_path)
    arch = model_config.architectures[0]
    if "forsequenceclassification" in arch.lower():
        return getattr(importlib.import_module("flashrag.retriever"), "CrossReranker")(
            config
        )
    else:
        return getattr(importlib.import_module("flashrag.retriever"), "BiReranker")(
            config
        )


def get_judger(config):
    judger_name = config["judger_name"]
    if "skr" in judger_name.lower():
        return getattr(importlib.import_module("flashrag.judger"), "SKRJudger")(config)
    elif "adaptive" in judger_name.lower():
        return getattr(importlib.import_module("flashrag.judger"), "AdaptiveJudger")(
            config
        )
    else:
        assert False, "No implementation!"


def get_refiner(config, retriever=None, generator=None):
    # 预定义默认路径字典
    DEFAULT_PATH_DICT = {
        "recomp_abstractive_nq": "fangyuan/nq_abstractive_compressor",
        "recomp:abstractive_tqa": "fangyuan/tqa_abstractive_compressor",
        "recomp:abstractive_hotpotqa": "fangyuan/hotpotqa_abstractive",
    }
    # 动态导入 flashrag.refiner 模块
    REFINER_MODULE = importlib.import_module("flashrag.refiner")

    refiner_name = config["refiner_name"]
    refiner_path = (
        config["refiner_model_path"]
        if config["refiner_model_path"] is not None
        else DEFAULT_PATH_DICT.get(refiner_name, None)
    )

    try:
        model_config = AutoConfig.from_pretrained(refiner_path)
        arch = model_config.architectures[0].lower()  # 保存小写的模型架构类型
        print(arch)
    except Exception as e:
        print("Warning", e)
        model_config, arch = "", ""

    # 根据不同的模型架构选择不同的 refiner 类
    if "recomp" in refiner_name or "bert" in arch:
        if model_config.model_type == "t5":
            refiner_class = "AbstractiveRecompRefiner"
        else:
            refiner_class = "ExtractiveRefiner"
    elif "lingua" in refiner_name:
        refiner_class = "LLMLinguaRefiner"
    elif "selective-context" in refiner_name or "sc" in refiner_name:
        refiner_class = "SelectiveContextRefiner"
    elif "kg-trace" in refiner_name:
        # 动态获取 KGTraceRefiner 类并创建其实例
        return getattr(REFINER_MODULE, "KGTraceRefiner")(config, retriever, generator)
    else:
        raise ValueError("No implementation!")

    return getattr(REFINER_MODULE, refiner_class)(config)


def hash_object(o) -> str:
    """Returns a character hash code of arbitrary Python objects."""
    import hashlib
    import io
    import dill
    import base58

    m = hashlib.blake2b()
    with io.BytesIO() as buffer:
        dill.dump(o, buffer)
        m.update(buffer.getbuffer())
        return base58.b58encode(m.digest()).decode()
    
    

