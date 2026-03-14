import re
import os
import yaml
import random
import datetime


class Config:
    def __init__(self, config_file_path=None, config_dict={}):
        """
        初始化 Config 类的实例。

        :param config_file_path: YAML 配置文件的路径。
        :param config_dict: 一个字典，包含额外的配置信息。
        """
        # 加载配置文件 variable_config就是输入的配置字典 file_config就是输入的yaml文件路径
        self.yaml_loader = self._build_yaml_loader()
        self.file_config = self._load_file_config(config_file_path)
        self.variable_config = config_dict
        # 合并file_config和variable_config 键相同是依照variable_config覆盖
        self.external_config = self._merge_external_config()
        # 获取"basic_config.yaml"
        self.internal_config = self._get_internal_config()
        # 合并内部+外部配置 键相同是依照外部配置覆盖
        self.final_config = self._get_final_config()
        # 检查最终配置是否有纰漏
        self._check_final_config()
        self._set_additional_key()

        self._init_device()
        self._set_seed()
        self._prepare_dir()

    def _build_yaml_loader(self):
        """
        创建一个自定义的 YAML 加载器，用于处理浮点数的特定格式。
        """
        loader = yaml.FullLoader
        # 添加一个解析器来处理浮点数的特定格式
        loader.add_implicit_resolver(
            "tag:yaml.org,2002:float",
            re.compile(
                """^(?:
             [-+]?(?:[0-9][0-9_]*)\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
            |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
            |\\.[0-9_]+(?:[eE][-+][0-9]+)?
            |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*
            |[-+]?\\.(?:inf|Inf|INF)
            |\\.(?:nan|NaN|NAN))$""",
                re.X,
            ),
            list("-+0123456789."),
        )
        return loader

    def _load_file_config(self, config_file_path: str):
        """
        从 YAML 文件中加载配置。

        :param config_file_path: YAML 文件的路径。
        :return: 一个包含配置信息的字典。
        """
        file_config = dict()
        if config_file_path:
            with open(config_file_path, "r", encoding="utf-8") as f:
                file_config.update(yaml.load(f.read(), Loader=self.yaml_loader))
        return file_config

    @staticmethod
    def _update_dict(old_dict: dict, new_dict: dict):
        """
        更新字典，如果两个字典中有相同的键且值是字典类型，则会递归更新。

        :param old_dict: 原始字典。
        :param new_dict: 要更新的字典。
        :return: 更新后的字典。
        """
        # 如果两个字典中有相同的键且值是字典类型，则会递归更新
        same_keys = []
        for key, value in new_dict.items():
            if key in old_dict and isinstance(value, dict):
                same_keys.append(key)
        for key in same_keys:
            old_item = old_dict[key]
            new_item = new_dict[key]
            old_item.update(new_item)
            new_dict[key] = old_item

        old_dict.update(new_dict)
        return old_dict

    def _merge_external_config(self):
        """
        合并外部配置（文件配置和变量配置）。
        优先级:给定的配置字典> 文件配置> 默认配置。
        :return: 合并后的外部配置字典。
        """
        external_config = dict()
        external_config = self._update_dict(external_config, self.file_config)
        external_config = self._update_dict(external_config, self.variable_config)

        return external_config

    def _get_internal_config(self):
        """
        获取内部配置(预定义的基础配置)。

        :return: 内部配置字典。
        """
        current_path = os.path.dirname(os.path.realpath(__file__))
        init_config_path = os.path.join(current_path, "basic_config.yaml")
        internal_config = self._load_file_config(init_config_path)

        return internal_config

    def _get_final_config(self):
        """
        获取最终配置，合并内部配置和外部配置。
        优先级:外部配置 > 内部配置
        :return: 最终配置字典。
        """
        final_config = dict()
        final_config = self._update_dict(final_config, self.internal_config)
        final_config = self._update_dict(final_config, self.external_config)

        return final_config

    def _check_final_config(self):
        """
        检查最终配置，确保配置中的某些键存在或有默认值。
        """
        # check split
        split = self.final_config["split"]
        if split is None:
            split = ["train", "dev", "test"]
        if isinstance(split, str):
            split = [split]
        self.final_config["split"] = split

    def _init_device(self):
        """
        初始化设备，根据配置中的 GPU 信息设置环境变量。
        """
        gpu_id = self.final_config["gpu_id"]
        if gpu_id is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            import torch

            self.final_config["device"] = torch.device("cuda")
        else:
            import torch

            self.final_config["device"] = torch.device("cpu")

    def _set_additional_key(self):
        """
        设置额外的键值对，例如数据集路径、模型路径等。
        """
        # 设置数据集路径
        dataset_name = self.final_config["dataset_name"]
        data_dir = self.final_config["data_dir"]
        self.final_config["dataset_path"] = os.path.join(data_dir, dataset_name)

        # 设置检索器和模型配置字典(用模型名称从字典索引)
        retrieval_method = self.final_config["retrieval_method"]
        model2path = self.final_config["model2path"]  # 模型到路径的映射
        model2pooling = self.final_config["model2pooling"]  # 模型到池化方法的映射
        method2index = self.final_config["method2index"]  # 方法到索引的映射

        generator_model = self.final_config["generator_model"]

        # 如果索引路径未设置，则尝试从检索方法的映射中获取
        if self.final_config["index_path"] is None:
            try:
                self.final_config["index_path"] = method2index[retrieval_method]
            except:
                print("Index is empty!!")
                assert False

        # 设置检索模型路径
        self.final_config["retrieval_model_path"] = model2path.get(
            retrieval_method, retrieval_method
        )
        # TODO: not support when `retrieval_model` is path

        # 定义一个内部函数来设置池化方法
        def set_pooling_method(method, model2pooling):
            # 如果model2pooling字典中有和method对应的key，就返回对应的value，否则返回mean方法
            for key, value in model2pooling.items():
                if key.lower() in method.lower():
                    return value
            return "mean"

        # 如果未设置检索池化方法，则根据retrieval_method从model2pooling找到对应的pooling方法
        if self.final_config.get("retrieval_pooling_method") is None:
            self.final_config["retrieval_pooling_method"] = set_pooling_method(
                retrieval_method, model2pooling
            )

        # 设置重排模型路径和池化方法
        rerank_model_name = self.final_config["rerank_model_name"]
        if self.final_config.get("rerank_model_path") is None:
            if rerank_model_name is not None:
                self.final_config["rerank_model_path"] = model2path.get(
                    rerank_model_name, rerank_model_name
                )
        if self.final_config["rerank_pooling_method"] is None:
            if rerank_model_name is not None:
                self.final_config["rerank_pooling_method"] = set_pooling_method(
                    rerank_model_name, model2pooling
                )

        # 设置生成模型路径
        if self.final_config.get("generator_model_path") is None:
            self.final_config["generator_model_path"] = model2path.get(
                generator_model, generator_model
            )

        # 如果配置中有精炼模型名称，则设置精炼模型路径
        if "refiner_name" in self.final_config:
            refiner_model = self.final_config["refiner_name"]
            if (
                "refiner_model_path" not in self.final_config
                or self.final_config["refiner_model_path"] is None
            ):
                self.final_config["refiner_model_path"] = model2path.get(
                    refiner_model, None
                )

        # 设置度量指标中的模型路径
        metric_setting = self.final_config["metric_setting"]
        metric_tokenizer_name = metric_setting.get("tokenizer_name", None)
        from flashrag.utils.constants import OPENAI_MODEL_DICT

        # 如果度量标记器名称不在模型字典中，则尝试从映射中获取
        if metric_tokenizer_name not in OPENAI_MODEL_DICT:
            metric_tokenizer_name = model2path.get(
                metric_tokenizer_name, metric_tokenizer_name
            )
            metric_setting["tokenizer_name"] = metric_tokenizer_name
            self.final_config["metric_setting"] = metric_setting

    def _prepare_dir(self):
        """
        准备目录，创建保存目录并保存配置文件。
        """
        base_save_dir = self.final_config["save_dir"]
        save_note = self.final_config.get("save_note")

        # 根据配置中的save_dir和save_note生成最终保存目录(不再附加时间戳)
        if save_note:
            final_save_dir = os.path.join(base_save_dir, save_note)
        else:
            final_save_dir = base_save_dir

        self.final_config["save_dir"] = final_save_dir
        os.makedirs(self.final_config["save_dir"], exist_ok=True)
        # save config parameters
        config_save_path = os.path.join(self.final_config["save_dir"], "config.yaml")
        with open(config_save_path, "w") as f:
            yaml.dump(self.final_config, f)

    def _set_seed(self):
        import torch
        import numpy as np

        seed = self.final_config["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def __setitem__(self, key, value):
        # 设置self.final_config的键值
        if not isinstance(key, str):
            raise TypeError("index must be a str.")
        self.final_config[key] = value

    def __getattr__(self, item):
        # 允许使用点语法来访问配置项
        if "final_config" not in self.__dict__:
            raise AttributeError("'Config' object has no attribute 'final_config'")
        if item in self.final_config:
            return self.final_config[item]
        raise AttributeError(f"'Config' object has no attribute '{item}'")

    def __getitem__(self, item):
        # 允许使用 config_instance['item'] 的语法来获取配置项的值
        return self.final_config.get(item)

    def __contains__(self, key):
        # 允许使用 key in config_instance 的语法来检查某个配置项是否存在
        if not isinstance(key, str):
            raise TypeError("index must be a str.")
        return key in self.final_config

    def __repr__(self):
        # 打印 Config 实例 用于调试
        return self.final_config.__str__()

    def get(self, key, default=None):
        """
        获取配置项的值，如果键不存在则返回默认值。
        类似字典的 get 方法用法。
        
        Args:
            key: 配置项的键名
            default: 如果键不存在时返回的默认值，默认为 None
            
        Returns:
            配置项的值，如果键不存在则返回默认值
            
        Example:
            config.get("retrieval_method", "default_method")
            config.get("non_existent_key", "default_value")
        """
        if not isinstance(key, str):
            raise TypeError("key must be a str.")
        return self.final_config.get(key, default)
