# 参考内容 https://blog.csdn.net/keeppractice/article/details/139280443
# Llama2 prompt template
"""
系统提示（prompt）是可选的。可有可无。
单个消息的具有可选的 system prompt:
<s>[INST] <<SYS>>
{your_system_message}
<</SYS>>
{user_message_1} [/INST]

多个user和assistant 消息示例:
<s>[INST] <<SYS>>
{your_system_message}
<</SYS>>
{user_message_1} [/INST] {model_reply_1}</s><s>[INST] {user_message_2} [/INST]

<s></s>：这些是来自 SentencePiece 的 BOS 和 EOS 令牌。当多轮对话中存在多条消息时，它们会将它们分开，包括用户输入和模型响应。
[INST][/INST]：这些令牌包含多轮对话中的用户消息。
<<SYS>><</SYS>>：这些令牌包含系统消息。

"""

# llama3/Llama3-8b-instruction prompt template
"""
示例1：
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{{system_prompt}}
<|eot_id|><|start_header_id|>user<|end_header_id|>
{{user_message}}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{{model_response}}
<|eot_id|>


<|begin_of_text|> 表示文本的开始。
<|start_header_id|>system<|end_header_id|> 定义了系统角色的消息，即AI助手的介绍。
<|eot_id|> 表示系统消息的结束。
<|start_header_id|>user<|end_header_id|> 定义了用户角色的消息，即用户的询问。
<|eot_id|> 表示用户消息的结束。
<|start_header_id|>assistant<|end_header_id|> 定义了助手角色的消息，即AI助手的回答。
<|eot_id|> 表示助手消息的结束。

示例2：
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
 
You are a helpful AI assistant for travel tips and recommendations<|eot_id|><|start_header_id|>user<|end_header_id|>
 
What can you help me with?<|eot_id|><|start_header_id|>assistant<|end_header_id|>
<|begin_of_text|>：指定提示的开始
<|start_header_id|>system<|end_header_id|>：指定以下消息的角色，即“系统”您是旅行提示和建议的有用 AI 助手：系统消息
<|eot_id|>：指定输入消息的结尾
<|start_header_id|>user<|end_header_id|>：指定以下消息的角色，即“用户”您能帮我什么？：用户消息
<|start_header_id|>assistant<|end_header_id|>：以助手标题结尾，提示模型开始生成。在此提示之后，Llama 3 通过生成 {{assistant_message}} 来完成它。它通过生成 <|eot_id|> 来表示 {{assistant_message}} 的结束。带有单个用户消息的示例提示




在大语言模型中，"system"和"assistant"这两个角色承担着不同的功能和责任：

1. **System（系统角色）**：
   - System角色主要负责为模型提供上下文信息和初始指令。它帮助定义对话的起始点，例如，可以设定为“你是一个助理”或“你是一名历史教师”。这个消息可以帮助设定对话的语境，以便AI更好地理解其在对话中的角色。
   - System角色还可以包含有关助手的描述、性格特征和遵循的指令或规则等信息，这有助于模型更好地理解如何回应用户的问题。

2. **Assistant（助手角色）**：
   - Assistant角色代表响应最终用户提示的实体。这个角色表示消息是助手（聊天模型）的响应。Assistant角色用于在当前请求中设置模型的先前响应，以保持对话的连贯性。
   - 助手是基于机器学习技术的AI，负责与用户进行交互，回答问题，提供服务，并根据用户的输入不断学习和改进。

总结来说，System角色用于设定对话的背景和模型的行为规则，而Assistant角色则是模型本身，负责理解用户的输入并生成相应的输出，以满足用户的需求。


"""