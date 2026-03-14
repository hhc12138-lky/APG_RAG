from transformers import AutoTokenizer, AutoConfig
import tiktoken


class PromptTemplate:
    placeholders = ["reference", "question"]
    base_system_prompt = (
        "Answer the question based on the given document only.  Do not use your internal knowledge or any information that is not explicitly provided in the document."
        "Only give me the answer and do not output any other words."
        "\nThe following are given documents.\n\n{reference}"
    )
    base_user_prompt = "Question: {question}"

    def __init__(
        self,
        config,
        system_prompt="",
        user_prompt="",
        reference_template=None,
        enable_chat=True,
    ):

        self.config = config
        self.is_openai = config["framework"] == "openai"
        self.max_input_len = config["generator_max_input_len"]
        if not self.is_openai:
            self.generator_path = config["generator_model_path"]
            model_config = AutoConfig.from_pretrained(
                self.generator_path, trust_remote_code=True
            )
            model_name = model_config._name_or_path.lower()
            self.is_chat = False
            if "chat" in model_name or "instruct" in model_name:
                self.is_chat = True
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.generator_path, trust_remote_code=True
            )
        else:
            self.is_chat = True
            self.enable_chat = True
            self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

        if len(system_prompt) == 0 and len(user_prompt) == 0:
            system_prompt = self.base_system_prompt
            user_prompt = self.base_user_prompt
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.enable_chat = enable_chat
        self.reference_template = reference_template

        # self._check_placeholder()

    def _check_placeholder(self):
        # check placeholder in prompt
        for holder in self.placeholders:
            flag = False
            for prompt in [self.system_prompt, self.user_prompt]:
                if f"{holder}" in prompt:
                    print(f"Find `{holder}` in template")
                    flag = True
                    break
            if not flag and holder != "reference":
                assert False

    def truncate_prompt(self, prompt):
        # 根据模型的最大输入长度限制来截断输入的提示
        if self.is_openai:
            truncated_messages = []
            total_tokens = 0
            # 如果是openai类型的prompt一定是list
            assert isinstance(prompt, list)
            for message in prompt:
                role_content = message["content"]
                encoded_message = self.tokenizer.encode(role_content)

                if total_tokens + len(encoded_message) <= self.max_input_len:
                    truncated_messages.append(message)
                    total_tokens += len(encoded_message)
                else:
                    # 打印一条消息，告知用户输入已被截断。计算剩余的 token 数量，解码这些 token，并将截断后的消息内容更新回原消息。
                    # 然后将这个消息添加到 truncated_messages 列表中，并中断循环。
                    print(
                        f"The input text length is greater than the maximum length ({total_tokens + len(encoded_message)} > {self.max_input_len}) and has been truncated!"
                    )
                    remaining_tokens = self.max_input_len - total_tokens
                    truncated_message = self.encoding.decode(
                        encoded_message[:remaining_tokens]
                    )
                    message["content"] = truncated_message
                    truncated_messages.append(message)
                    break

            return truncated_messages

        else:
            # 非openai类型的prompt是str
            assert isinstance(prompt, str)
            tokenized_prompt = self.tokenizer(
                prompt, truncation=False, return_tensors="pt"
            ).input_ids[0]

            if len(tokenized_prompt) > self.max_input_len:
                print(
                    f"The input text length is greater than the maximum length ({len(tokenized_prompt)} > {self.max_input_len}) and has been truncated!"
                )
                half = int(self.max_input_len / 2)
                prompt = self.tokenizer.decode(
                    tokenized_prompt[:half], skip_special_tokens=True
                ) + self.tokenizer.decode(
                    tokenized_prompt[-half:], skip_special_tokens=True
                )
            return prompt

    def get_string(
        self,
        question=None,
        retrieval_result=None,
        formatted_reference=None,
        previous_gen=None,
        messages=None,
        **params,
    ):
        if messages is not None:
            if isinstance(messages, str):
                return self.truncate_prompt(messages)
            if self.is_chat and self.enable_chat:
                if self.is_openai:
                    for item in input:
                        if item["role"] == "system":
                            item["role"] = "assistant"
                    self.truncate_prompt(messages)
                else:
                    # 这里的chat_template参数不用设置 报错说要设置是给的模型不兼容 缺少tokenizer_config.json
                    prompt = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    return self.truncate_prompt(prompt)
            else:
                prompt = "\n\n".join(
                    [message["content"] for message in messages if message["content"]]
                )
                return self.truncate_prompt(prompt)

        if formatted_reference is None:
            if retrieval_result is not None:
                formatted_reference = self.format_reference(retrieval_result)
            else:
                formatted_reference = ""

        input_params = {"question": question, "reference": formatted_reference}
        input_params.update(**params)

        system_prompt = self.system_prompt.format(**input_params)
        user_prompt = self.user_prompt.format(**input_params)

        # TODO: chat模型会带有chat_template 可能会报错
        if self.is_chat and self.enable_chat:
            input = []
            if system_prompt != "":
                input.append({"role": "system", "content": system_prompt})
            if user_prompt != "":
                input.append({"role": "user", "content": user_prompt})
            if self.is_openai:
                for item in input:
                    if item["role"] == "system":
                        item["role"] = "assistant"
            else:
                # 这里的chat_template参数不用设置 报错说要设置是给的模型不兼容 缺少tokenizer_config.json
                input = self.tokenizer.apply_chat_template(
                    input,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            input = "\n\n".join(
                [prompt for prompt in [system_prompt, user_prompt] if prompt != ""]
            )

        if (
            previous_gen is not None
            and previous_gen not in ["", " "]
            and self.is_openai is False
        ):
            input += previous_gen

        return self.truncate_prompt(input)

    def get_string_with_varying_examplars(
        self,
        question,
        retrieval_result=None,
        formatted_reference=None,
        previous_gen=None,
        examplars=[],
        tokenizer=None,
        max_length=2048,
        **params,
    ):
        """
        Select the maximum number of examplars that can be placed in the prompt
        """

        final_examplars = None
        num = len(examplars)
        while len(examplars) > 0:
            for num in range(len(examplars), 0, -1):
                possible_prompt = self.get_string(
                    question=question,
                    retrieval_result=retrieval_result,
                    formatted_reference=formatted_reference,
                    previous_gen=previous_gen,
                    examplars="\n\n".join(examplars[:num]),
                    **params,
                )

                possible_prompt_tokens = tokenizer.encode(possible_prompt)
                if len(possible_prompt_tokens) <= max_length:
                    final_examplars = examplars[:num]
                    break
            if final_examplars is None:
                examplars = examplars[1:]
            else:
                break
        if final_examplars is None:
            final_examplars = []

        final_prompt = self.get_string(
            question=question,
            retrieval_result=retrieval_result,
            formatted_reference=formatted_reference,
            previous_gen=previous_gen,
            examplars="\n\n".join(final_examplars[:num]),
            **params,
        )

        return final_prompt

    def format_reference(self, retrieval_result):
        format_reference = ""
        for idx, doc_item in enumerate(retrieval_result):
            content = doc_item["contents"]
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            if self.reference_template is not None:
                format_reference += self.reference_template.format(
                    idx=idx, title=title, text=text
                )
            else:
                format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"

        return format_reference


class OpenAI_API_PromptTemplate:
    """Prompt template class specifically for OpenAI API.
    No tokenizer needed, directly transmits text as messages list.
    Compatible with OpenAIGenerator.
    """
    placeholders = ["reference", "question"]
    base_system_prompt = (
        "Answer the question based on the given document only.  Do not use your internal knowledge or any information that is not explicitly provided in the document."
        "Only give me the answer and do not output any other words."
        "\nThe following are given documents.\n\n{reference}"
    )
    base_user_prompt = "Question: {question}"

    def __init__(
        self,
        config,
        system_prompt="",
        user_prompt="",
        reference_template=None,
        enable_chat=True,
    ):
        """
        Initialize OpenAIPromptTemplate.
        
        Args:
            config: Configuration dictionary
            system_prompt: System prompt template string
            user_prompt: User prompt template string
            reference_template: Template for formatting references
            enable_chat: Whether to use chat format (always True for API)
        """
        self.config = config
        self.is_openai_api = config.get("framework") == "openai"
        self.max_input_len = config.get("generator_max_input_len", 8192)
        self.enable_chat = enable_chat  # Always True for API-based generation
        self.is_chat = True  # API always uses chat format

        if len(system_prompt) == 0 and len(user_prompt) == 0:
            system_prompt = self.base_system_prompt
            user_prompt = self.base_user_prompt
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.reference_template = reference_template

    def truncate_prompt(self, prompt):
        """
        Truncate prompt if it exceeds max_input_len.
        For OpenAI API, we do simple character-based truncation.
        
        Args:
            prompt: List of message dicts or string
            
        Returns:
            Truncated prompt in the same format
        """
        if isinstance(prompt, list):
            # List of message dicts format
            truncated_messages = []
            total_chars = 0
            char_limit = self.max_input_len * 4  # Rough estimate: 1 token ≈ 4 chars
            original_total_chars = 0
            
            for message in prompt:
                role_content = message["content"]
                content_length = len(role_content)
                original_total_chars += content_length
                
                if total_chars + content_length <= char_limit:
                    truncated_messages.append(message)
                    total_chars += content_length
                else:
                    # Truncate the last message
                    remaining_chars = char_limit - total_chars
                    if remaining_chars > 0:
                        truncated_content = role_content[:remaining_chars]
                        truncated_message = {
                            "role": message["role"],
                            "content": truncated_content
                        }
                        truncated_messages.append(truncated_message)
                    break
            truncated_total_chars = sum(len(msg["content"]) for msg in truncated_messages)
            if original_total_chars > truncated_total_chars:
                exceeded_chars = max(0, original_total_chars - char_limit)
                truncated_chars = original_total_chars - truncated_total_chars
                print(
                    "[OpenAI_API_PromptTemplate] Input messages exceeded limit "
                    f"by {exceeded_chars} chars. Truncated {truncated_chars} chars "
                    f"(kept {truncated_total_chars}/{original_total_chars})."
                )
            return truncated_messages
        else:
            # String format - simple truncation
            char_limit = self.max_input_len * 4  # Rough estimate
            original_len = len(prompt)
            if original_len > char_limit:
                # Keep beginning and end
                half = char_limit // 2
                kept_prefix = prompt[:half]
                kept_suffix = prompt[-half:] if half > 0 else ""
                prompt = kept_prefix + "\n...[truncated]...\n" + kept_suffix
                kept_chars = len(kept_prefix) + len(kept_suffix)
                truncated_chars = original_len - kept_chars
                exceeded_chars = original_len - char_limit
                print(
                    "[OpenAI_API_PromptTemplate] Input text exceeded limit "
                    f"by {exceeded_chars} chars. Truncated {truncated_chars} chars "
                    f"(kept {kept_chars}/{original_len})."
                )
            return prompt

    def get_string(
        self,
        question=None,
        retrieval_result=None,
        formatted_reference=None,
        previous_gen=None,
        messages=None,
        **params,
    ):
        """
        Get formatted prompt string or message list for OpenAI API.
        
        Args:
            question: Question string
            retrieval_result: List of retrieval results
            formatted_reference: Pre-formatted reference string
            previous_gen: Previous generation (not used for API)
            messages: Pre-formatted messages list (if provided, use directly)
            **params: Additional parameters for template formatting
            
        Returns:
            List of message dicts in format: [{"role": "system", "content": "..."}, ...]
        """
        # ========== 阶段1: 处理已提供的 messages（快速路径） ==========
        # 如果调用者已经提供了格式化好的消息列表，直接处理并返回，无需重新构建
        if messages is not None:
            # 情况1: messages 是字符串，转换为消息列表格式
            if isinstance(messages, str):
                # 将单个字符串转换为用户消息格式
                messages = [{"role": "user", "content": messages}]
            
            # 情况2: messages 是列表，需要规范化格式
            if isinstance(messages, list):
                formatted_messages = []
                for msg in messages:
                    # 子情况2.1: 消息是字典格式，确保包含 role 和 content
                    if isinstance(msg, dict) and "content" in msg:
                        formatted_messages.append({
                            "role": msg.get("role", "user"),  # 如果没有指定 role，默认为 "user"
                            "content": msg["content"]
                        })
                    # 子情况2.2: 消息是字符串，转换为用户消息
                    elif isinstance(msg, str):
                        formatted_messages.append({"role": "user", "content": msg})
                
                # 截断提示词（防止超出模型长度限制）并返回
                return self.truncate_prompt(formatted_messages)

        # ========== 阶段2: 格式化参考内容（reference） ==========
        # 如果没有提供已格式化的 reference，需要从 retrieval_result 生成
        if formatted_reference is None:
            if retrieval_result is not None:
                # 调用 format_reference 方法将检索结果列表格式化为字符串
                # 例如：将 [{"id": "doc1", "contents": "..."}, ...] 转换为格式化的文本
                formatted_reference = self.format_reference(retrieval_result)
            else:
                # 如果没有检索结果，reference 为空字符串
                formatted_reference = ""

        # ========== 阶段3: 准备模板参数 ==========
        # 构建用于填充提示词模板的参数字典
        input_params = {
            "question": question or "",  # 问题文本，如果为 None 则使用空字符串
            "reference": formatted_reference  # 格式化后的参考内容
        }
        # 合并额外的参数（允许调用者传入自定义参数覆盖或扩展模板变量）
        input_params.update(**params)

        # ========== 阶段4: 使用模板格式化提示词 ==========
        # 使用 Python 的 str.format() 方法填充模板中的占位符
        # 例如：system_prompt 可能是 "你是一个助手。问题：{question}\n参考：{reference}"
        system_prompt = self.system_prompt.format(**input_params)
        user_prompt = self.user_prompt.format(**input_params)

        # ========== 阶段5: 构建 OpenAI API 格式的消息列表 ==========
        # OpenAI Chat API 需要消息列表格式：[{"role": "system", "content": "..."}, ...]
        messages = []
        
        # 添加 system 消息（如果存在且非空）
        # system 消息通常包含指令、角色定义等
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        
        # 添加 user 消息（如果存在且非空）
        # user 消息包含用户的问题和参考内容
        if user_prompt and user_prompt.strip():
            messages.append({"role": "user", "content": user_prompt})

        # ========== 阶段6: 确保消息列表不为空 ==========
        # 如果经过上述处理后消息列表仍为空（理论上不应该发生），添加一个空的用户消息
        # 这确保 API 调用不会因为空消息列表而失败
        if not messages:
            messages.append({"role": "user", "content": ""})

        # ========== 阶段7: 截断并返回 ==========
        # 调用 truncate_prompt 方法确保消息总长度不超过模型限制
        # 如果超出限制，会从后往前截断内容，保留 system 消息和 user 消息的开头部分
        return self.truncate_prompt(messages)

    def format_reference(self, retrieval_result):
        """
        Format retrieval results into reference string.
        
        Args:
            retrieval_result: List of retrieval result dicts
            
        Returns:
            Formatted reference string
        """
        format_reference = ""
        for idx, doc_item in enumerate(retrieval_result):
            # Handle different dict structures
            if isinstance(doc_item, dict):
                if "contents" in doc_item:
                    content = doc_item["contents"]
                elif "content" in doc_item:
                    content = doc_item["content"]
                else:
                    # Try to get the first string value
                    content = str(doc_item.get("text", doc_item.get("body", "")))
            else:
                content = str(doc_item)
            
            # Split title and text
            content_lines = content.split("\n")
            title = content_lines[0] if content_lines else ""
            text = "\n".join(content_lines[1:]) if len(content_lines) > 1 else ""
            
            if self.reference_template is not None:
                format_reference += self.reference_template.format(
                    idx=idx, title=title, text=text
                )
            else:
                format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"

        return format_reference
