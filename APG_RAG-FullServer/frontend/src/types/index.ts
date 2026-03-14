// 创建类型定义文件
export interface ChatMessage {
  role: 'user' | 'assistant' | 'system'
  content: string
}

export interface ChatHistory {
  id: number
  title: string
  time: Date
  messages: ChatMessage[]
}

