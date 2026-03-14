import { ChatMessage } from '../types'
import axios from './axios'
import router from '../router'
import { sha256 } from '../utils/crypto'

// 接口定义
interface StreamChunk {
  type?:
    | 'think'
    | 'response'
    | 'apg_started'
    | 'apg_iter_graph'
    | 'apg_answer_done'
    | 'apg_done'
    | 'error'
  content: string
  graphStep?: any
  meta?: Record<string, any>
  preserveSpace?: boolean
}

export interface UserCreate {
  username: string
  email: string
  password: string
}

export interface UserLogin {
  email: string
  password: string
}

export interface Token {
  access_token: string
  token_type: string
}

export interface Conversation {
  id: number
  created_at: string
  title: string
  status: 'ongoing' | 'completed'
  dialogue_type: string
}

export interface Message {
  id: number
  conversation_id: number
  sender: 'user' | 'assistant'
  content: string
  created_at: string
  message_type: string
}

export interface KnowledgeBase {
  id: number
  name: string
  created_at: string
  updated_at: string
  document_count: number
}

export interface KnowledgeBaseDocument {
  id: number
  knowledge_base_id: number
  file_name: string
  file_size: number
  created_at: string
  chunk_count?: number
}

export class ApiService {
  private static baseUrl = import.meta.env.VITE_API_BASE_URL

  private static parseErrorDetail(raw: string, status: number): string {
    if (!raw) {
      return `HTTP error! status: ${status}`
    }

    try {
      const parsed = JSON.parse(raw)
      if (typeof parsed?.detail === 'string' && parsed.detail.trim()) {
        return parsed.detail.trim()
      }
      if (typeof parsed?.message === 'string' && parsed.message.trim()) {
        return parsed.message.trim()
      }
    } catch {
      // fallback to raw text
    }

    return raw
  }

  private static async raiseHttpError(response: Response): Promise<never> {
    if (response.status === 401) {
      await AuthService.logout()
      throw new Error('登录状态已失效，请重新登录。')
    }
    const raw = await response.text()
    throw new Error(this.parseErrorDetail(raw, response.status))
  }

  // 处理聊天消息流
  static async handleChatStream(reader: ReadableStreamDefaultReader<Uint8Array>, 
                              onChunk: (chunk: StreamChunk) => void) {
    const decoder = new TextDecoder()
    let thinkContent = ''
    let responseContent = ''
    let isInThinkingMode = false
    let sseBuffer = ''

    const processContent = (rawContent: string) => {
      const content = rawContent.trim()
      if (!content || content === '[DONE]') return

      // APG 新协议：结构化 SSE 事件
      try {
        const parsed = JSON.parse(content)
        if (parsed && typeof parsed === 'object') {
          // 协议 A: 标准事件信封 {event, payload, ...}
          if (parsed.event) {
            const event = String(parsed.event)
            const payload = parsed.payload || {}

            if (event === 'apg_iter_graph') {
              onChunk({ type: 'apg_iter_graph', content: '', graphStep: payload })
              return
            }

            if (event === 'apg_answer_chunk') {
              responseContent += String(payload.text ?? '')
              onChunk({
                type: 'response',
                content: responseContent,
                preserveSpace: true,
              })
              return
            }

            if (event === 'apg_started') {
              onChunk({ type: 'apg_started', content: '', meta: payload })
              return
            }

            if (event === 'apg_answer_done') {
              onChunk({ type: 'apg_answer_done', content: '', meta: payload })
              return
            }

            if (event === 'apg_done') {
              onChunk({ type: 'apg_done', content: '', meta: payload })
              return
            }

            if (event === 'apg_error') {
              onChunk({
                type: 'error',
                content: String(payload.message ?? 'APG 执行失败'),
              })
              return
            }
          }

          // 协议 B: 旧版直接快照 {iter_num, action_type, items_count, graph_json}
          if ('graph_json' in parsed && 'iter_num' in parsed) {
            onChunk({ type: 'apg_iter_graph', content: '', graphStep: parsed })
            return
          }

          // 协议 C: 旧版包装 {type:'apg_iter_graph', graphStep:{...}}
          if (parsed.type === 'apg_iter_graph' && parsed.graphStep) {
            onChunk({ type: 'apg_iter_graph', content: '', graphStep: parsed.graphStep })
            return
          }
        }
      } catch {
        // 保持兼容旧流格式，解析失败继续走原有逻辑
      }
      
      // 清理内容 (移除引号和转义)
      const cleanContent = content
        .replace(/^"|"$/g, '') // 移除开头和结尾的引号
        .replace(/\\"/g, '"')  // 处理转义的引号
        .replace(/\\n/g, '\n') // 处理转义的换行符
      
      // 检查是否包含思考过程标记
      if (content.includes('<think>')) {
        isInThinkingMode = true
        const thinkMatch = content.match(/<think>([\s\S]*?)<\/think>/);
        
        if (thinkMatch && thinkMatch[1]) {
          // 如果找到完整标签，提取内容
          thinkContent = thinkMatch[1].trim()
            .replace(/^"|"$/g, '') // 额外清理引号
            .replace(/\\"/g, '"');
          onChunk({ type: 'think', content: thinkContent })
          isInThinkingMode = false
        } else {
          // 提取部分内容
          const startContent = content.split('<think>')[1];
          if (startContent) {
            thinkContent = startContent.trim()
              .replace(/^"|"$/g, '') // 额外清理引号
              .replace(/\\"/g, '"');
            onChunk({ type: 'think', content: thinkContent })
          }
        }
      } else if (content.includes('</think>')) {
        // 处理结束标签
        isInThinkingMode = false
        
        // 提取结束标签前的内容
        const endContent = content.split('</think>')[0];
        if (endContent) {
          thinkContent += endContent.trim()
            .replace(/^"|"$/g, '') // 额外清理引号
            .replace(/\\"/g, '"');
          onChunk({ type: 'think', content: thinkContent })
        }
        
        // 检查标签后的内容
        const afterThink = content.split('</think>')[1];
        if (afterThink && afterThink.trim()) {
          responseContent += afterThink.trim()
            .replace(/^"|"$/g, '') // 额外清理引号
            .replace(/\\"/g, '"');
          onChunk({ type: 'response', content: responseContent })
        }
      } else if (isInThinkingMode) {
        // 思考模式中的内容
        thinkContent += cleanContent;
        onChunk({ type: 'think', content: thinkContent })
      } else {
        // 普通响应
        responseContent += cleanContent;
        onChunk({ type: 'response', content: responseContent })
      }
    }
    
    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) {
          sseBuffer += decoder.decode()
          break
        }

        // 解码当前数据块，并使用 buffer 处理被拆分的 SSE 事件
        sseBuffer += decoder.decode(value, { stream: true })
        sseBuffer = sseBuffer.replace(/\r\n/g, '\n')

        let eventBoundary = sseBuffer.indexOf('\n\n')
        while (eventBoundary !== -1) {
          const rawEvent = sseBuffer.slice(0, eventBoundary)
          sseBuffer = sseBuffer.slice(eventBoundary + 2)

          if (rawEvent.trim()) {
            const eventLines = rawEvent.split('\n')
            const dataLines = eventLines
              .filter((line) => line.startsWith('data:'))
              .map((line) => line.slice(5).trimStart())

            if (dataLines.length > 0) {
              processContent(dataLines.join('\n'))
            }
          }

          eventBoundary = sseBuffer.indexOf('\n\n')
        }
      }

      // 流结束后，尝试处理最后残留的一个事件（容错）
      if (sseBuffer.trim()) {
        const eventLines = sseBuffer.replace(/\r\n/g, '\n').split('\n')
        const dataLines = eventLines
          .filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).trimStart())
        if (dataLines.length > 0) {
          processContent(dataLines.join('\n'))
        }
      }
    } catch (error) {
      console.error('Error reading stream:', error)
      throw error
    }
  }

  // 创建新会话
  static async createConversation(options?: {
    dialogue_type?: string
    knowledge_base_id?: number
  }): Promise<number> {
    const response = await fetch(`${this.baseUrl}/api/conversations`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      },
      body: JSON.stringify({
        user_id: localStorage.getItem('user_id'),
        dialogue_type: options?.dialogue_type,
        knowledge_base_id: options?.knowledge_base_id
      })
    })

    if (!response.ok) {
      await this.raiseHttpError(response)
    }

    const data = await response.json()
    return data.conversation_id
  }

  // 聊天接口
  static async chat(messages: ChatMessage[], conversationId: number) {
    if (!conversationId) {
      throw new Error('Missing conversation_id')
    }

    const response = await fetch(`${this.baseUrl}/api/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      },
      body: JSON.stringify({
        messages,
        user_id: localStorage.getItem('user_id'),
        conversation_id: conversationId
      })
    })

    if (!response.ok) {
      await this.raiseHttpError(response)
    }

    return response.body?.getReader()
  }

  // APG 接口
  static async apg(messages: ChatMessage[], conversationId: number) {
    if (!conversationId) {
      throw new Error('Missing conversation_id')
    }

    const response = await fetch(`${this.baseUrl}/api/apg`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      },
      body: JSON.stringify({
        messages,
        user_id: localStorage.getItem('user_id'),
        conversation_id: conversationId
      })
    })

    if (!response.ok) {
      await this.raiseHttpError(response)
    }

    return response.body?.getReader()
  }

  // RAG 接口
  static async ragChat(
    messages: ChatMessage[],
    conversationId: number,
    knowledgeBaseId: number,
    topK: number = 5
  ) {
    if (!conversationId) {
      throw new Error('Missing conversation_id')
    }
    if (!knowledgeBaseId) {
      throw new Error('Missing knowledge_base_id')
    }

    const response = await fetch(`${this.baseUrl}/api/rag/chat`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      },
      body: JSON.stringify({
        messages,
        user_id: localStorage.getItem('user_id'),
        conversation_id: conversationId,
        knowledge_base_id: knowledgeBaseId,
        top_k: topK
      })
    })

    if (!response.ok) {
      await this.raiseHttpError(response)
    }

    return response.body?.getReader()
  }

  // 搜索接口
  // 获取用户的所有会话
  static async getUserConversations(userId: string): Promise<Conversation[]> {
    const response = await fetch(`${this.baseUrl}/api/conversations/user/${userId}`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      }
    })

    if (!response.ok) {
      await this.raiseHttpError(response)
    }

    return response.json()
  }

  // 获取特定会话的所有消息
  static async getConversationMessages(conversationId: number): Promise<Message[]> {
    const userId = localStorage.getItem('user_id')
    const response = await fetch(`${this.baseUrl}/api/conversations/${conversationId}/messages?user_id=${userId}`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      }
    })

    if (!response.ok) {
      await this.raiseHttpError(response)
    }

    return response.json()
  }

  // 删除会话
  static async deleteConversation(conversationId: number): Promise<void> {
    const userId = localStorage.getItem('user_id')
    if (!userId) {
      throw new Error('No user ID found')
    }

    const response = await fetch(`${this.baseUrl}/api/conversations/${conversationId}?user_id=${encodeURIComponent(userId)}`, {
      method: 'DELETE',
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      }
    })

    if (!response.ok) {
      await this.raiseHttpError(response)
    }
  }

  // 更新会话名称
  static async updateConversationName(conversationId: number, name: string): Promise<void> {
    const response = await fetch(`${this.baseUrl}/api/conversations/${conversationId}/name`, {
      method: 'PUT',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      },
      body: JSON.stringify({ name })
    })

    if (!response.ok) {
      await this.raiseHttpError(response)
    }
  }

  static async getKnowledgeBases(): Promise<KnowledgeBase[]> {
    const response = await fetch(`${this.baseUrl}/api/kb`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      }
    })
    if (!response.ok) {
      await this.raiseHttpError(response)
    }
    return response.json()
  }

  static async createKnowledgeBase(name: string): Promise<KnowledgeBase> {
    const response = await fetch(`${this.baseUrl}/api/kb`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      },
      body: JSON.stringify({ name })
    })
    if (!response.ok) {
      await this.raiseHttpError(response)
    }
    return response.json()
  }

  static async deleteKnowledgeBase(knowledgeBaseId: number): Promise<void> {
    const response = await fetch(`${this.baseUrl}/api/kb/${knowledgeBaseId}`, {
      method: 'DELETE',
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      }
    })
    if (!response.ok) {
      await this.raiseHttpError(response)
    }
  }

  static async getKnowledgeBaseDocuments(knowledgeBaseId: number): Promise<KnowledgeBaseDocument[]> {
    const response = await fetch(`${this.baseUrl}/api/kb/${knowledgeBaseId}/documents`, {
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      }
    })
    if (!response.ok) {
      await this.raiseHttpError(response)
    }
    return response.json()
  }

  static async uploadKnowledgeBaseDocument(
    knowledgeBaseId: number,
    file: File
  ): Promise<KnowledgeBaseDocument> {
    const formData = new FormData()
    formData.append('file', file)
    const response = await fetch(`${this.baseUrl}/api/kb/${knowledgeBaseId}/documents`, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      },
      body: formData
    })
    if (!response.ok) {
      await this.raiseHttpError(response)
    }
    return response.json()
  }

  static async deleteKnowledgeBaseDocument(knowledgeBaseId: number, documentId: number): Promise<void> {
    const response = await fetch(`${this.baseUrl}/api/kb/${knowledgeBaseId}/documents/${documentId}`, {
      method: 'DELETE',
      headers: {
        'Authorization': `Bearer ${localStorage.getItem('token')}`
      }
    })
    if (!response.ok) {
      await this.raiseHttpError(response)
    }
  }
}

export const AuthService = {
  async register(data: UserCreate): Promise<Token> {
    const hashedPassword = await sha256(data.password)
    const response = await axios.post('/api/register', {
      username: data.username,
      email: data.email,
      password: hashedPassword
    })
    return response.data
  },

  async login(data: UserLogin): Promise<Token> {
    const hashedPassword = await sha256(data.password)
    const response = await axios.post('/api/token', {
      email: data.email,
      password: hashedPassword
    }, {
      headers: {
        'Content-Type': 'application/json'
      }
    })
    return response.data
  },

  async logout() {
    localStorage.removeItem('token')
    localStorage.removeItem('user_id')
    router.push('/login')
  },

  async validateToken() {
    try {
      await axios.get('/api/users/me')
      return true
    } catch {
      return false
    }
  },

  async getUserInfo() {
    const response = await axios.get('/api/users/me')
    return response.data
  }
}
