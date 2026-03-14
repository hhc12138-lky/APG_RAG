<template>
  <div class="app-container" :class="[userStore.theme, panelLayoutClass]" :style="panelLayoutStyle">
    <!-- 侧边栏 -->
    <div class="sidebar" :class="{ 'sidebar-collapsed': isSidebarCollapsed }">
      <div class="sidebar-header">
        <div class="logo-wrapper">
          <span class="logo-text"><span class="logo-highlight">APG-RAG</span></span>
          <button class="collapse-btn" @click="toggleSidebar">
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path d="M6 2L2 8L6 14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
            </svg>
          </button>
        </div>
      </div>
      
      <!-- 添加历史聊天列表 -->
      <div class="chat-history">
        <button class="new-chat-btn" @click="startNewChat">
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <path d="M8 3.33334V12.6667" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
            <path d="M12.6667 8L3.33333 8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
          </svg>
          开启新对话
        </button>
        <button class="manage-kb-btn" @click="goKnowledgeBaseManager">编辑知识库</button>
        
        <div class="history-list">
          <div v-for="conversation in conversationStore.conversations" 
               :key="conversation.id"
               :class="['history-item', { active: conversation.id === conversationStore.currentConversationId }]">
            <div class="history-item-main" @click="handleConversationClick(conversation.id)">
              <div class="history-content">
                <span class="history-title">{{ conversation.title }}</span>
                <span class="history-time">{{ formatTime(new Date(conversation.created_at)) }}</span>
              </div>
              <div class="history-actions">
                <button
                  class="history-action-btn history-rename-btn"
                  title="重命名对话"
                  @click.stop="showRenameDialog(conversation)"
                >
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
                    <path d="M4 20H8L18 10L14 6L4 16V20Z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>
                    <path d="M12 8L16 12" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
                  </svg>
                </button>
                <button
                  class="history-action-btn history-delete-btn"
                  title="删除对话"
                  @click.stop="confirmDelete(conversation.id)"
                >
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none">
                    <path d="M5 7H19" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
                    <path d="M10 11V17" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
                    <path d="M14 11V17" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>
                    <path d="M8 7L9 4H15L16 7" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
                    <path d="M8 20H16C16.5523 20 17 19.5523 17 19V7H7V19C7 19.5523 7.44772 20 8 20Z" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>
                  </svg>
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- 底部个人信息 -->
      <div class="user-section">

        <div class="user-menu" @click.stop="showUserMenu = !showUserMenu">
          <div class="user-avatar">
            <img :src="userAvatarSrc" alt="用户头像" />
          </div>
          <span class="user-text">{{ userStore.username }}</span>
        </div>
        
        <!-- 用户菜单 -->
        <div v-if="showUserMenu" class="user-dropdown">
          <div class="menu-item" @click="openLogoutConfirm">
            <svg width="16" height="16" viewBox="0 0 16 16">
              <path d="M6 14H3C2.44772 14 2 13.5523 2 13V3C2 2.44772 2.44772 2 3 2H6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
              <path d="M10 11L14 8L10 5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
              <path d="M14 8H6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
            </svg>
            退出登录
          </div>
        </div>
      </div>
    </div>

    <!-- 添加展开按钮 -->
    <button v-if="isSidebarCollapsed && apgPanelMode === 'hidden'" 
            class="expand-btn" 
            @click="toggleSidebar">
      <svg width="16" height="16" viewBox="0 0 16 16" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path d="M10 2L14 8L10 14" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/>
      </svg>
    </button>

    <!-- 主聊天区域 -->
    <div class="chat-container" id="chat-container">
      <div class="chat-content">
        <!-- 初始状态：欢迎消息和输入框在一起居中 -->
        <div v-if="!messages.length" class="initial-state">
          <div class="welcome-message">
            <h2>我是 APG-RAG, 很高兴见到你!</h2>
          </div>
          <div class="chat-input">
            <div class="input-wrapper">
              <textarea
                v-model="userInput"
                class="chat-input-field"
                rows="1"
                placeholder="给 APG-RAG 发送消息"
                @input="autoResizeInput"
                @keydown="handleInputKeydown"
              ></textarea>
              <div class="button-group">
                <div class="left-buttons">
                  <button 
                    class="tool-btn"
                    :class="{ 'tool-btn-active': isApgMode }"
                    @click="toggleApgMode"
                  >
                    <div class="icon">🔄</div>
                    APG验证
                  </button>
                  <button 
                    class="tool-btn"
                    :class="{ 'tool-btn-active': isRagMode }"
                    @click="toggleRagMode"
                  >
                    <div class="icon">📚</div>
                    知识库问答
                  </button>
                </div>
                <div class="right-buttons">
                  <button 
                    class="send-btn" 
                    :class="{ 'send-btn-active': userInput.trim() }" 
                    :disabled="!userInput.trim()"
                    @click="sendMessage"
                  >
                    <div class="icon">
                      <svg width="14" height="16" viewBox="0 0 14 16" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <path fill-rule="evenodd" clip-rule="evenodd" d="M7 16c-.595 0-1.077-.462-1.077-1.032V1.032C5.923.462 6.405 0 7 0s1.077.462 1.077 1.032v13.936C8.077 15.538 7.595 16 7 16z" fill="currentColor"/>
                        <path fill-rule="evenodd" clip-rule="evenodd" d="M.315 7.44a1.002 1.002 0 0 1 0-1.46L6.238.302a1.11 1.11 0 0 1 1.523 0c.421.403.421 1.057 0 1.46L1.838 7.44a1.11 1.11 0 0 1-1.523 0z" fill="currentColor"/>
                        <path fill-rule="evenodd" clip-rule="evenodd" d="M13.685 7.44a1.11 1.11 0 0 1-1.523 0L6.238 1.762a1.002 1.002 0 0 1 0-1.46 1.11 1.11 0 0 1 1.523 0l5.924 5.678c.42.403.42 1.056 0 1.46z" fill="currentColor"/>
                      </svg>
                    </div>
                  </button>
                </div>
              </div>
              <div v-if="isRagMode" class="rag-kb-tip">
                当前知识库：{{ selectedKnowledgeBaseName || '未选择' }}
                <button class="kb-tip-link" @click="openKnowledgeBasePicker">切换</button>
              </div>
            </div>
          </div>
        </div>
        
        <!-- 对话状态：消息列表在上，输入框在底部 -->
        <div v-else class="chat-state">
          <div class="chat-messages">
            <div v-for="(message, index) in messages" 
                 :key="index"
                 :class="['message', message.role === 'user' ? 'user-message' : 'assistant-message']">
              <div class="message-avatar">
                <img v-if="message.role === 'user'" :src="userAvatarSrc" alt="用户头像" />
                <img v-else :src="aiAvatarSrc" alt="AI头像" />
              </div>
              <div class="message-content" v-html="renderMessage(message)"></div>
            </div>
          </div>
          <div class="chat-input-container">
            <!-- 原有的聊天输入框 -->
            <div class="chat-input">
              <div class="input-wrapper">
                <textarea
                  v-model="userInput"
                  class="chat-input-field"
                  rows="1"
                  placeholder="给 APG-RAG 发送消息"
                  @input="autoResizeInput"
                  @keydown="handleInputKeydown"
                ></textarea>
                <div class="button-group">
                  <div class="left-buttons">
                  <button 
                    class="tool-btn"
                    :class="{ 'tool-btn-active': isApgMode }"
                    @click="toggleApgMode"
                  >
                    <div class="icon">🔄</div>
                    APG验证
                  </button>
                    <button 
                      class="tool-btn"
                      :class="{ 'tool-btn-active': isRagMode }"
                      @click="toggleRagMode"
                    >
                      <div class="icon">📚</div>
                      知识库问答
                    </button>
                  </div>
                  <div class="right-buttons">
                    <button 
                      class="send-btn" 
                      :class="{ 'send-btn-active': userInput.trim() }" 
                      :disabled="!userInput.trim()"
                      @click="sendMessage"
                    >
                      <div class="icon">
                        <svg width="14" height="16" viewBox="0 0 14 16" fill="none" xmlns="http://www.w3.org/2000/svg">
                          <path fill-rule="evenodd" clip-rule="evenodd" d="M7 16c-.595 0-1.077-.462-1.077-1.032V1.032C5.923.462 6.405 0 7 0s1.077.462 1.077 1.032v13.936C8.077 15.538 7.595 16 7 16z" fill="currentColor"/>
                          <path fill-rule="evenodd" clip-rule="evenodd" d="M.315 7.44a1.002 1.002 0 0 1 0-1.46L6.238.302a1.11 1.11 0 0 1 1.523 0c.421.403.421 1.057 0 1.46L1.838 7.44a1.11 1.11 0 0 1-1.523 0z" fill="currentColor"/>
                          <path fill-rule="evenodd" clip-rule="evenodd" d="M13.685 7.44a1.11 1.11 0 0 1-1.523 0L6.238 1.762a1.002 1.002 0 0 1 0-1.46 1.11 1.11 0 0 1 1.523 0l5.924 5.678c.42.403.42 1.056 0 1.46z" fill="currentColor"/>
                        </svg>
                      </div>
                    </button>
                  </div>
                </div>
                <div v-if="isRagMode" class="rag-kb-tip">
                  当前知识库：{{ selectedKnowledgeBaseName || '未选择' }}
                  <button class="kb-tip-link" @click="openKnowledgeBasePicker">切换</button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <ApgGraphPanel
      v-if="apgPanelMode !== 'hidden'"
      :mode="apgPanelMode"
      :split-width-vw="apgSplitWidthVw"
      :steps="apgGraphSteps"
      :current-step-index="apgCurrentStepIndex"
      :is-running="isApgStreaming"
      @update:currentStepIndex="apgCurrentStepIndex = $event"
      @set-mode="handleSetApgPanelMode"
      @resize-split="handleApgPanelResize"
      @minimize="handleApgPanelMinimize"
    />
    <button
      v-if="apgPanelMode === 'hidden' && apgGraphSteps.length"
      class="graph-panel-open-btn"
      @click="openApgPanel"
    >
      展开 APG 过程
    </button>

    <div v-if="showKbPickerModal" class="modal-overlay">
      <div class="modal-content kb-picker-modal">
        <h3>选择知识库</h3>
        <p>开启知识库问答前，请先选择要使用的知识库。</p>
        <select v-model="pendingKnowledgeBaseId" class="kb-picker-select">
          <option :value="null">请选择知识库</option>
          <option v-for="kb in knowledgeBases" :key="kb.id" :value="kb.id">
            {{ kb.name }} · {{ kb.document_count }} 个文档
          </option>
        </select>
        <div class="modal-actions">
          <button class="cancel-btn" @click="cancelKnowledgeBaseSelection">取消</button>
          <button class="confirm-btn" @click="confirmKnowledgeBaseSelection">确认</button>
        </div>
      </div>
    </div>
    
    <!-- 重命名对话框 -->
    <div v-if="showRenameModal" class="modal-overlay">
      <div class="modal-content">
        <h3>重命名对话</h3>
        <input 
          v-model="newConversationName" 
          type="text" 
          class="rename-input" 
          placeholder="请输入新名称"
          @keyup.enter="confirmRename"
        />
        <div class="modal-actions">
          <button class="cancel-btn" @click="cancelRename">取消</button>
          <button class="confirm-btn" @click="confirmRename">确认</button>
        </div>
      </div>
    </div>
    
    <!-- 删除确认对话框 -->
    <div v-if="showDeleteConfirm" class="modal-overlay">
      <div class="modal-content">
        <h3>确认删除</h3>
        <p>确定要删除这个对话吗？此操作无法撤销。</p>
        <div class="modal-actions">
          <button class="cancel-btn" @click="cancelDelete">取消</button>
          <button class="confirm-delete-btn" @click="executeDelete">删除</button>
        </div>
      </div>
    </div>

    <!-- 退出登录确认对话框 -->
    <div v-if="showLogoutConfirm" class="modal-overlay">
      <div class="modal-content">
        <h3>确认退出</h3>
        <p>确定要退出登录吗？</p>
        <div class="modal-actions">
          <button class="cancel-btn" @click="cancelLogout">取消</button>
          <button class="confirm-btn" @click="executeLogout">退出登录</button>
        </div>
      </div>
    </div>
    
  </div>
</template>

<script setup lang="ts">
import { ref, computed, nextTick, onMounted, onUnmounted, watch } from 'vue'
import MarkdownIt from 'markdown-it'
import { useRouter } from 'vue-router'
import {
  ApiService,
  AuthService,
  type Conversation,
  type KnowledgeBase,
} from '../services/api'
import { useUserStore } from '../stores/user'
import { useConversationStore } from '../stores/conversation'
import type { ChatMessage } from '../types'
import userAvatarPlaceholder from '../assets/avatars/user-placeholder.svg'
import aiAvatarPlaceholder from '../assets/avatars/ai-placeholder.svg'
import ApgGraphPanel from '../components/ApgGraphPanel.vue'

interface StreamResponse {
  content: string
  done: boolean
}

interface ExecutionResponse {
  type: 'conclusion' | 'process' | 'files' | 'cost' | 'error' | 'done'
  content: any
}

interface ExecutionRequest {
  prompt: string
  taskId?: string
}

interface ChatRequest {
  messages: {
    role: string
    content: string
  }[]
}

interface MessageUI {
  role: string
  content: string
  thinking?: string
  conclusion?: string
  process?: string
  files?: {
    files: string[]
    urls: string[]
  }
  cost?: {
    total: number
    details: Record<string, number>
  }
  hasDetails?: boolean
  showDetails?: boolean
}

interface ChatHistory {
  id: number
  title: string
  time: Date
  messages: MessageUI[]
}

interface GraphNodeJson {
  node_id: string
  node_type: string
  instruction?: string | null
  result?: string | null
  status?: string | null
  parent_ids?: string[]
}

interface GraphEdgeJson {
  from: string
  to: string
}

interface ApgPlanItem {
  instruction?: string
  parent_node_id?: string[] | string
  parent_ids?: string[] | string
  target_node_id?: string
  node_id?: string
  [key: string]: unknown
}

interface ApgGraphStep {
  iter_num: number | string
  action_type: string
  items_count: number
  plan_action_type?: string | null
  plan_items?: ApgPlanItem[]
  plan_raw_output?: string | null
  plan_action?: {
    type?: string
    items?: ApgPlanItem[]
    [key: string]: unknown
  } | null
  graph_json: {
    nodes: GraphNodeJson[]
    edges: GraphEdgeJson[]
    metadata?: Record<string, unknown>
  }
}

const userInput = ref('')
const messages = ref<MessageUI[]>([])
const isSidebarCollapsed = ref(false)
const chatHistory = ref<ChatHistory[]>([])
const currentChatIndex = ref(0)
const currentAgent = ref('openai')
const currentResponse = ref('')
const ws = ref<WebSocket | null>(null)
const isApgMode = ref(false)
const isRagMode = ref(false)
const thinkStartTime = ref<number | null>(null)
const knowledgeBases = ref<KnowledgeBase[]>([])
const selectedKnowledgeBaseId = ref<number | null>(null)
const pendingKnowledgeBaseId = ref<number | null>(null)
const showKbPickerModal = ref(false)
const userAvatarSrc = userAvatarPlaceholder
const aiAvatarSrc = aiAvatarPlaceholder
const apgGraphSteps = ref<ApgGraphStep[]>([])
const apgCurrentStepIndex = ref(0)
const apgPanelMode = ref<'hidden' | 'split' | 'fullscreen'>('hidden')
const isApgStreaming = ref(false)
const apgSplitWidthVw = ref(50)
const ACTIVE_KB_STORAGE_KEY = 'active_kb_id'

const panelLayoutClass = computed(() => {
  if (apgPanelMode.value === 'split') return 'apg-panel-split'
  if (apgPanelMode.value === 'fullscreen') return 'apg-panel-fullscreen'
  return ''
})

const panelLayoutStyle = computed(() => ({
  '--apg-panel-width': `${apgSplitWidthVw.value}vw`,
}))

const selectedKnowledgeBaseName = computed(() => {
  if (!selectedKnowledgeBaseId.value) return ''
  const kb = knowledgeBases.value.find((item) => item.id === selectedKnowledgeBaseId.value)
  return kb?.name || ''
})

const md = new MarkdownIt({
  breaks: true,
  linkify: true,
  typographer: true
})

const scrollToBottom = async () => {
  await nextTick()
  const container = document.querySelector('.chat-container')
  if (container) {
    // 使用平滑滚动
    container.scrollTo({
      top: container.scrollHeight,
      behavior: 'smooth'
    })
  }
}

const MAX_INPUT_HEIGHT = 160

const resizeInput = (textarea: HTMLTextAreaElement) => {
  textarea.style.height = 'auto'
  textarea.style.height = `${Math.min(textarea.scrollHeight, MAX_INPUT_HEIGHT)}px`
  textarea.style.overflowY = textarea.scrollHeight > MAX_INPUT_HEIGHT ? 'auto' : 'hidden'
}

const autoResizeInput = (event: Event) => {
  const textarea = event.target as HTMLTextAreaElement | null
  if (!textarea) return
  resizeInput(textarea)
}

const resetInputHeights = async () => {
  await nextTick()
  document.querySelectorAll<HTMLTextAreaElement>('.chat-input-field').forEach((textarea) => {
    textarea.style.height = 'auto'
    textarea.style.overflowY = 'hidden'
  })
}

const handleInputKeydown = (event: KeyboardEvent) => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return
  event.preventDefault()
  void sendMessage()
}

const sortGraphSteps = (steps: ApgGraphStep[]) => {
  return [...steps].sort((a, b) => {
    const getOrder = (value: number | string) => {
      if (value === 'final') return Number.MAX_SAFE_INTEGER
      const parsed = Number(value)
      return Number.isNaN(parsed) ? Number.MAX_SAFE_INTEGER - 1 : parsed
    }
    return getOrder(a.iter_num) - getOrder(b.iter_num)
  })
}

const upsertApgGraphStep = (step: ApgGraphStep) => {
  const next = [...apgGraphSteps.value]
  const index = next.findIndex(
    (item) =>
      String(item.iter_num) === String(step.iter_num) && item.action_type === step.action_type
  )
  if (index >= 0) {
    next[index] = step
  } else {
    next.push(step)
  }
  apgGraphSteps.value = sortGraphSteps(next)
  if (apgPanelMode.value !== 'hidden') {
    apgCurrentStepIndex.value = Math.max(0, apgGraphSteps.value.length - 1)
  }
}

const handleSetApgPanelMode = (mode: 'split' | 'fullscreen') => {
  isSidebarCollapsed.value = true
  if (mode === 'split' && window.innerWidth < 1100) {
    apgPanelMode.value = 'fullscreen'
    return
  }
  apgPanelMode.value = mode
}

const handleApgPanelResize = (nextWidthVw: number) => {
  apgSplitWidthVw.value = nextWidthVw
}

const handleApgPanelMinimize = () => {
  apgPanelMode.value = 'hidden'
}

const openApgPanel = () => {
  handleSetApgPanelMode('split')
}

const router = useRouter()
const userStore = useUserStore()
const conversationStore = useConversationStore()

// 对话重命名相关变量
const showRenameModal = ref(false)
const conversationToRename = ref<Conversation | null>(null)
const newConversationName = ref('')

// 对话删除相关变量
const showDeleteConfirm = ref(false)
const conversationIdToDelete = ref<number | null>(null)
const showLogoutConfirm = ref(false)
const isSwitchingRagConversation = ref(false)

const loadKnowledgeBases = async () => {
  try {
    knowledgeBases.value = await ApiService.getKnowledgeBases()
    if (!knowledgeBases.value.length) {
      selectedKnowledgeBaseId.value = null
      return
    }

    const localId = Number(localStorage.getItem(ACTIVE_KB_STORAGE_KEY))
    const localIdValid =
      Number.isFinite(localId) && localId > 0 && knowledgeBases.value.some((item) => item.id === localId)

    if (localIdValid && !selectedKnowledgeBaseId.value) {
      selectedKnowledgeBaseId.value = localId
      return
    }
    if (
      selectedKnowledgeBaseId.value &&
      !knowledgeBases.value.some((item) => item.id === selectedKnowledgeBaseId.value)
    ) {
      selectedKnowledgeBaseId.value = localIdValid ? localId : knowledgeBases.value[0].id
      return
    }
    if (!selectedKnowledgeBaseId.value) {
      selectedKnowledgeBaseId.value = knowledgeBases.value[0].id
    }
  } catch (error) {
    console.error('Failed to load knowledge bases:', error)
  }
}

const goKnowledgeBaseManager = () => {
  router.push('/knowledge-base')
}

const openKnowledgeBasePicker = async () => {
  try {
    await loadKnowledgeBases()
    if (!knowledgeBases.value.length) {
      alert('当前还没有可用知识库，请先点击“编辑知识库”创建。')
      isRagMode.value = false
      return
    }
    pendingKnowledgeBaseId.value = selectedKnowledgeBaseId.value ?? knowledgeBases.value[0].id
    showKbPickerModal.value = true
  } catch (error) {
    console.error('Failed to open knowledge base picker:', error)
    alert('加载知识库失败，请稍后重试。')
  }
}

const confirmKnowledgeBaseSelection = async () => {
  if (!pendingKnowledgeBaseId.value) {
    alert('请选择知识库')
    return
  }
  const changed = selectedKnowledgeBaseId.value !== pendingKnowledgeBaseId.value
  selectedKnowledgeBaseId.value = pendingKnowledgeBaseId.value
  localStorage.setItem(ACTIVE_KB_STORAGE_KEY, String(pendingKnowledgeBaseId.value))
  showKbPickerModal.value = false

  if (isRagMode.value && changed && conversationStore.currentConversationId) {
    await ensureRagConversationForSelectedKb()
  }
}

const cancelKnowledgeBaseSelection = () => {
  showKbPickerModal.value = false
  pendingKnowledgeBaseId.value = selectedKnowledgeBaseId.value
  if (isRagMode.value && !selectedKnowledgeBaseId.value) {
    isRagMode.value = false
  }
}

// 挂载函数重载
onMounted(async () => {
  try {
    const userInfo = await AuthService.getUserInfo()
    userStore.setUserInfo(userInfo)
    // 加载用户的会话列表
    await conversationStore.loadUserConversations()
    await loadKnowledgeBases()
    // 创建新会话
    if (conversationStore.isNewConversation) {
      await conversationStore.createNewConversation()
    }
  } catch (error: any) {
    if (error?.response?.status === 401) {
      await AuthService.logout()
      return
    }
    console.error('Failed to fetch user info:', error)
  }
})

// 修改开启新会话的方法
const startNewChat = async () => {
  try {
    if (isRagMode.value) {
      if (!selectedKnowledgeBaseId.value) {
        await openKnowledgeBasePicker()
      }
      if (!selectedKnowledgeBaseId.value) {
        return
      }
      await conversationStore.createNewConversation({
        dialogueType: 'RAG',
        knowledgeBaseId: selectedKnowledgeBaseId.value,
      })
    } else if (isApgMode.value) {
      await conversationStore.createNewConversation({ dialogueType: 'APG' })
    } else {
      await conversationStore.createNewConversation({ dialogueType: 'NORMAL' })
    }
    // 创建新会话后刷新会话列表
    await conversationStore.loadUserConversations()
    messages.value = []
    currentChatIndex.value = 0
    scrollToBottom()
  } catch (error) {
    console.error('Failed to start new chat:', error)
  }
}

const ensureRagConversationForSelectedKb = async () => {
  if (!isRagMode.value || !selectedKnowledgeBaseId.value) return
  if (isSwitchingRagConversation.value) return

  try {
    isSwitchingRagConversation.value = true
    await conversationStore.createNewConversation({
      dialogueType: 'RAG',
      knowledgeBaseId: selectedKnowledgeBaseId.value,
    })
    await conversationStore.loadUserConversations()
    messages.value = []
    apgGraphSteps.value = []
    apgCurrentStepIndex.value = 0
    await scrollToBottom()
  } catch (error) {
    console.error('Failed to switch RAG conversation for selected knowledge base:', error)
    alert('切换知识库后自动创建 RAG 会话失败，请手动点击“开启新对话”重试。')
  } finally {
    isSwitchingRagConversation.value = false
  }
}

const loadChat = (index: number) => {
  currentChatIndex.value = index
  messages.value = [...chatHistory.value[index].messages]
  scrollToBottom()
}

const formatTime = (date: Date) => {
  return new Intl.DateTimeFormat('zh-CN', {
    month: 'numeric',
    day: 'numeric',
    hour: 'numeric',
    minute: 'numeric'
  }).format(date)
}

const renderMessage = (message: MessageUI) => {
  // 清理内容中的转义字符和多余的引号
  const cleanContent = (text: string) => {
    if (!text) return '';
    
    // 移除可能存在的data:前缀
    text = text.replace(/^data:\s*/g, '');
    
    // 移除多余的引号
    // 如果文本以引号开始和结束，移除它们
    text = text.replace(/^["']|["']$/g, '');
    
    // 移除每行开头的引号
    text = text.split('\n').map(line => line.replace(/^["']\s*/, '')).join('\n');
    
    // 移除每行结尾的引号
    text = text.split('\n').map(line => line.replace(/\s*["']$/, '')).join('\n');
    
    // 移除文本中连续的两个引号
    text = text.replace(/""/g, '');
    
    // 替换转义的换行符
    text = text.replace(/\\n/g, '\n');
    
    // 替换转义的引号
    text = text.replace(/\\"/g, '"');
    
    return text;
  };

  // 如果包含APG验证过程（使用Markdown格式）
  if (message.content.includes('### APG验证过程')) {
    // 分割内容为APG验证过程和回复
    const parts = message.content.split('---');
    
    // 清理并渲染内容
    const cleanParts = parts.map(part => cleanContent(part));
    
    // 渲染为Markdown
    if (parts.length > 1) {
      // 有APG验证过程和回复
      return `
        <div class="message-wrapper">
          <div class="thinking-process">
            <div class="thinking-content">
              ${md.render(cleanParts[0])}
            </div>
          </div>
          <div class="message-text">
            ${md.render(cleanParts[1])}
          </div>
        </div>
      `;
    } else {
      // 只有APG验证过程
      return `
        <div class="message-wrapper">
          <div class="thinking-process">
            <div class="thinking-content">
              ${md.render(cleanParts[0])}
            </div>
          </div>
        </div>
      `;
    }
  }

  // 处理普通消息内容
  return md.render(cleanContent(message.content));
};

// 修改处理流式响应的函数，在每次内容更新时都滚动
const handleStreamResponse = async (reader: ReadableStreamDefaultReader<Uint8Array>, 
                                  onData: (content: string) => void) => {
  const decoder = new TextDecoder()
  
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    
    const text = decoder.decode(value)
    const lines = text.split('\n')
    
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue
      
      const content = line.slice(6)
      if (content === '[DONE]') continue

      onData(content)
      // 每次更新内容后滚动
      scrollToBottom()
    }
  }
}

// 修改 sendMessage 中的搜索部分
const sendMessage = async () => {
  if (!userInput.value.trim()) return

  try {
    if (!conversationStore.currentConversationId) {
      await startNewChat()
    }
    if (!conversationStore.currentConversationId) {
      throw new Error('会话创建失败')
    }

    const userMessage = {
      role: 'user' as const,
      content: userInput.value
    }
    messages.value.push(userMessage)
    userInput.value = ''
    await resetInputHeights()

    if (isApgMode.value) {
      apgGraphSteps.value = []
      apgCurrentStepIndex.value = 0
      handleSetApgPanelMode('split')
      isApgStreaming.value = true
      const reader = await ApiService.apg([userMessage], conversationStore.currentConversationId!)
      if (!reader) throw new Error('No reader available')
      try {
        await handleChatStream(reader)
      } finally {
        isApgStreaming.value = false
      }
    } else if (isRagMode.value) {
      if (!selectedKnowledgeBaseId.value) {
        await openKnowledgeBasePicker()
      }
      if (!selectedKnowledgeBaseId.value) {
        throw new Error('请先选择知识库')
      }
      const reader = await ApiService.ragChat(
        [userMessage],
        conversationStore.currentConversationId!,
        selectedKnowledgeBaseId.value,
        5
      )
      if (!reader) throw new Error('No reader available')
      await handleChatStream(reader)
    } else {
      const reader = await ApiService.chat([userMessage], conversationStore.currentConversationId!)
      if (!reader) throw new Error('No reader available')
      await handleChatStream(reader)
    }

    await scrollToBottom()
    // 发送消息后刷新会话列表
    await conversationStore.loadUserConversations()
  } catch (error) {
    console.error('Error:', error)
    messages.value.push({
      role: 'assistant' as const,
      content: '抱歉，发生了错误，请稍后重试。'
    })
  }
}

const selectAgent = (agent: string) => {
  if (agent === 'TwoAgentChat') {
    messages.value = []
    messages.value.push({
      role: 'assistant',
      content: '已切换到 TwoAgentChat 模式。请描述您的任务，我会协助您完成。'
    })
  }
  currentAgent.value = agent
}

const toggleSidebar = () => {
  if (apgPanelMode.value !== 'hidden') {
    isSidebarCollapsed.value = true
    return
  }
  isSidebarCollapsed.value = !isSidebarCollapsed.value;
}

const toggleApgMode = () => {
  isApgMode.value = !isApgMode.value
  if (isApgMode.value) {
    isRagMode.value = false
  }
}

const toggleRagMode = async () => {
  isRagMode.value = !isRagMode.value
  if (isRagMode.value) {
    isApgMode.value = false
    isApgStreaming.value = false
    apgPanelMode.value = 'hidden'
    if (!selectedKnowledgeBaseId.value) {
      await openKnowledgeBasePicker()
    }
    if (!selectedKnowledgeBaseId.value) {
      isRagMode.value = false
    }
  }
}

// 监听消息变化
watch(messages, () => {
  scrollToBottom()
}, { deep: true })

watch(apgPanelMode, (mode) => {
  if (mode !== 'hidden') {
    isSidebarCollapsed.value = true
  }
})

watch(selectedKnowledgeBaseId, async (newKbId, oldKbId) => {
  if (newKbId) {
    localStorage.setItem(ACTIVE_KB_STORAGE_KEY, String(newKbId))
  }
  if (!isRagMode.value) return
  if (!newKbId) return
  if (oldKbId === undefined || oldKbId === null) return
  if (newKbId === oldKbId) return
  await ensureRagConversationForSelectedKb()
})

// 添加 ResizeObserver 来监听内容高度变化
onMounted(() => {
  const container = document.querySelector('.chat-container')
  if (container) {
    const resizeObserver = new ResizeObserver(() => {
      scrollToBottom()
    })
    
    resizeObserver.observe(container)
    
    // 组件卸载时清理
    onUnmounted(() => {
      resizeObserver.disconnect()
    })
  }
})

const showUserMenu = ref(false)

const openLogoutConfirm = () => {
  showUserMenu.value = false
  showLogoutConfirm.value = true
}

const cancelLogout = () => {
  showLogoutConfirm.value = false
}

const executeLogout = async () => {
  showLogoutConfirm.value = false
  await AuthService.logout()
}

// 关闭菜单的点击外部处理
const handleClickOutside = (event: MouseEvent) => {
  const target = event.target as HTMLElement
  if (!target.closest('.user-section')) {
    showUserMenu.value = false
  }
}

onMounted(() => {
  document.addEventListener('click', handleClickOutside)
})

onUnmounted(() => {
  document.removeEventListener('click', handleClickOutside)
})

const handleChatStream = async (reader: ReadableStreamDefaultReader<Uint8Array>) => {
  try {
    // 添加助手消息
    messages.value.push({
      role: 'assistant',
      content: '',
      thinking: '' // 添加thinking字段用于存储APG验证过程
    })
    
    let hasResponse = false;
    
    // 使用ApiService处理流
    await ApiService.handleChatStream(reader, (chunk) => {
      if (chunk.type === 'apg_iter_graph' && chunk.graphStep) {
        upsertApgGraphStep(chunk.graphStep as ApgGraphStep)
        return
      }

      if (chunk.type === 'apg_done') {
        isApgStreaming.value = false
        return
      }

      if (chunk.type === 'error') {
        const lastMessage = messages.value[messages.value.length - 1]
        if (lastMessage) {
          lastMessage.content = chunk.content || '抱歉，APG 执行出现错误，请稍后重试。'
        }
        isApgStreaming.value = false
        return
      }

      // 清理内容的函数
      const cleanChunkContent = (content: string) => {
        if (!content) return '';
        
        // 移除可能的data:前缀
        content = content.replace(/^data:\s*/g, '');
        
        // 移除多余的引号
        // 如果文本以引号开始和结束，移除它们
        content = content.replace(/^["']|["']$/g, '');
        
        // 移除每行开头的引号
        content = content.split('\n').map(line => line.replace(/^["']\s*/, '')).join('\n');
        
        // 移除每行结尾的引号
        content = content.split('\n').map(line => line.replace(/\s*["']$/, '')).join('\n');
        
        // 移除文本中连续的两个引号
        content = content.replace(/""/g, '');
        
        // 替换转义的换行符
        content = content.replace(/\\n/g, '\n');
        
        // 替换转义的引号
        content = content.replace(/\\"/g, '"');
        
        return content;
      };
      
      const lastMessage = messages.value[messages.value.length - 1]
      if (!lastMessage) return
      
      if (chunk.type === 'think') {
        // 存储APG验证过程，但不修改content字段
        lastMessage.thinking = cleanChunkContent(chunk.content);
        
        // 只有在APG验证模式下才显示APG验证过程
        if (isApgMode.value) {
          // 如果已经有普通响应，则将APG验证过程放在前面
          if (hasResponse) {
            lastMessage.content = `### APG验证过程\n\n${lastMessage.thinking}\n\n---\n\n${lastMessage.content}`
          } else {
            // 否则只显示APG验证过程
            lastMessage.content = `### APG验证过程\n\n${lastMessage.thinking}`
          }
        }
      } else if (chunk.type === 'response') {
        // 清理响应内容
        const cleanResponse = chunk.preserveSpace ? chunk.content : cleanChunkContent(chunk.content);
        hasResponse = true;
        
        // 如果是普通响应，检查是否在APG验证模式下且有APG验证过程
        if (isApgMode.value && lastMessage.thinking) {
          // APG验证模式：在回复前添加APG验证过程
          lastMessage.content = `### APG验证过程\n\n${lastMessage.thinking}\n\n---\n\n${cleanResponse}`
        } else {
          // 普通模式：只显示回复内容
          lastMessage.content = cleanResponse;
        }
      }
    })
    
    await scrollToBottom()
  } catch (error) {
    console.error('Error handling chat stream:', error)
    const lastMessage = messages.value[messages.value.length - 1]
    lastMessage.content = '抱歉，发生了错误，请稍后重试。'
  }
}

// 处理会话点击
const handleConversationClick = async (conversationId: number) => {
  try {
    await conversationStore.loadConversationMessages(conversationId)
    // 转换消息格式以匹配现有的渲染逻辑
    messages.value = conversationStore.currentMessages.map(msg => ({
      role: msg.sender === 'user' ? 'user' : 'assistant',
      content: msg.content
    } as MessageUI))
  } catch (error) {
    console.error('Failed to load conversation:', error)
  }
}

// 显示重命名对话框
const showRenameDialog = (conversation: Conversation) => {
  conversationToRename.value = conversation
  newConversationName.value = conversation.title
  showRenameModal.value = true
}

// 确认重命名对话
const confirmRename = async () => {
  if (!conversationToRename.value || !newConversationName.value.trim()) return
  
  try {
    await conversationStore.updateConversationName(
      conversationToRename.value.id,
      newConversationName.value.trim()
    )
    showRenameModal.value = false
    conversationToRename.value = null
    newConversationName.value = ''
  } catch (error) {
    console.error('Failed to rename conversation:', error)
  }
}

// 取消重命名对话
const cancelRename = () => {
  showRenameModal.value = false
  conversationToRename.value = null
  newConversationName.value = ''
}

// 显示删除确认对话框
const confirmDelete = (conversationId: number) => {
  conversationIdToDelete.value = conversationId
  showDeleteConfirm.value = true
}

// 确认删除对话
const executeDelete = async () => {
  if (!conversationIdToDelete.value) return
  
  try {
    await conversationStore.deleteConversation(conversationIdToDelete.value)
    showDeleteConfirm.value = false
    conversationIdToDelete.value = null
    
    // 如果删除的是当前会话，创建新会话
    if (conversationStore.isNewConversation) {
      await startNewChat()
      messages.value = []
    }
  } catch (error) {
    console.error('Failed to delete conversation:', error)
  }
}

// 取消删除对话
const cancelDelete = () => {
  showDeleteConfirm.value = false
  conversationIdToDelete.value = null
}

</script>

<style>
/* 添加全局样式 */
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

body {
  margin: 0;
  padding: 0;
  overflow: hidden;
}
</style>

<style scoped>
/* 根容器 */
.app-container {
  display: flex;
  width: 100vw;
  height: 100vh;
  overflow: hidden;
  background-color: #1e1e1e;
}

.app-container.light {
  background-color: #ffffff;
  color: #333333;
}

.app-container.light .sidebar {
  background-color: #f5f5f5;
  border-right-color: #e0e0e0;
}

.app-container.light .chat-input {
  background-color: #f5f5f5;
}

.app-container.light input,
.app-container.light .chat-input-field {
  color: #333333;
}

/* 左侧栏 */
.sidebar {
  width: 260px;
  height: 100vh;
  background-color: #2d2d2d;
  border-right: 1px solid #333;
  display: flex;
  flex-direction: column;
  transition: width 0.3s ease;
}

.sidebar-collapsed {
  width: 0;
}

/* 右侧聊天区域 */
.chat-container {
  flex: 1;
  height: 100vh;
  display: flex;
  flex-direction: column;
  background-color: #1e1e1e;
  overflow-y: auto;
  scrollbar-width: thin;
  scrollbar-color: #4a4a4a #1e1e1e;
}

/* 聊天内容区域 */
.chat-content {
  flex: 1;
  display: flex;
  flex-direction: column;
  width: 100%;
  height: 100%;
  transition: all 0.3s ease;
  overflow-y: visible;
  position: relative;
}

.chat-container::-webkit-scrollbar {
  width: 8px;
  position: absolute;
  right: 0;
}

.chat-container::-webkit-scrollbar-track {
  background: #1e1e1e;
}

.chat-container::-webkit-scrollbar-thumb {
  background-color: #4a4a4a;
  border-radius: 4px;
  border: 2px solid #1e1e1e;
}

.chat-container::-webkit-scrollbar-thumb:hover {
  background-color: #666;
}

/* 初始状态样式 */
.initial-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 40px;
  margin: auto;
  width: 100%;
  max-width: 600px;
  opacity: 1;
  transform: translateY(0);
  transition: all 0.3s ease;
}

/* 对话状态样式 */
.chat-state {
  display: flex;
  flex-direction: column;
  width: 100%;
  max-width: 800px;
  margin: 0 auto;
  padding: 20px;
  min-height: 100%;
  position: relative;
}

@keyframes slideUp {
  from {
    opacity: 0;
    transform: translateY(20px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

/* 消息区域样式 */
.chat-messages {
  flex: 1;
  padding-bottom: 280px; /* 增加更多底部padding，确保内容不被遮挡 */
}

.chat-input-container {
  position: fixed;
  bottom: 0;
  left: calc(50% + 130px); /* 考虑侧边栏宽度的一半 (260px / 2 = 130px) */
  transform: translateX(-50%);
  width: 100%;
  max-width: 800px;
  background-color: #1e1e1e;
  padding: 0 20px 20px; /* 修改padding */
  border-top: 1px solid #333;
  z-index: 10;
  transition: left 0.3s ease; /* 添加过渡效果 */
}

/* 当侧边栏收起时的样式 */
.sidebar-collapsed ~ .chat-container .chat-input-container {
  left: 50%; /* 侧边栏收起时回到中间 */
}

.chat-input {
  width: 100%;
  margin-bottom: 8px;
  transition: all 0.3s ease;
}

.chat-input .input-wrapper {
  max-width: 800px;
}

/* 聊天框样式 */
.center-chat-box {
  display: flex;
  flex-direction: column;
  gap: 40px;
  width: 100%;
  max-width: 600px;
}

/* 欢迎消息样式 */
.welcome-message {
  text-align: center;
}

.welcome-message h2 {
  color: #fff;
  font-size: 24px;
  margin: 0;
  font-weight: normal;
}

.welcome-message p {
  color: #666;
  font-size: 13px;
  margin: 0;
  margin-top: 2px;
}

/* 消息样式 */
.message {
  padding: 12px 20px;
  display: flex;
  align-items: flex-start;
  gap: 12px;
  width: 100%;
  animation: fadeIn 0.3s ease;
}

@keyframes fadeIn {
  from {
    opacity: 0;
    transform: translateY(10px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

/* 用户消息样式 */
.user-message {
  background-color: #1e1e1e;
  flex-direction: row-reverse;
}

/* AI消息样式 */
.assistant-message {
  background: none;
}

/* 头像样式 */
.message-avatar {
  width: 36px;
  height: 36px;
  flex-shrink: 0;
}

.user-message .message-avatar {
  color: #666;
}

/* 消息内容样式 */
.message-content {
  font-size: 14px;
  line-height: 1.6;
  color: #fff;
}

/* 底部个人信息样式 */
.user-section {
  padding: 16px;
  border-top: 1px solid #333;
  margin-top: auto;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.user-menu {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 8px 12px;
  cursor: pointer;
  border-radius: 6px;
  transition: all 0.2s;
  color: #fff;
}

.user-menu:hover {
  background-color: rgba(255, 255, 255, 0.1);
}

.arrow-icon {
  transition: transform 0.2s;
}

.user-menu:hover .arrow-icon {
  transform: rotate(180deg);
}

.user-dropdown {
  position: absolute;
  bottom: 100%;
  left: 0;
  right: 0;
  background: #2d2d2d;
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 -4px 12px rgba(0, 0, 0, 0.2);
  margin: 0 8px 8px;
  z-index: 1000;
}

.menu-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 12px 16px;
  color: #fff;
  cursor: pointer;
  transition: all 0.2s;
}

.menu-item:hover {
  background: rgba(255, 255, 255, 0.1);
}

.menu-item:last-child {
  color: #ff4b4b;
}

.menu-item:last-child:hover {
  background: rgba(255, 75, 75, 0.1);
}

.user-avatar {
  width: 24px;
  height: 24px;
  color: #888;
}

.user-text {
  font-size: 14px;
  color: #fff;
}

/* 侧边栏样式 */
.sidebar-header {
  padding: 16px;
  border-bottom: 1px solid #333;
}

.logo-wrapper {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 16px;
}

.logo-text {
  color: #fff;
  font-size: 18px;
  font-weight: 500;
  letter-spacing: 0.5px;
  background: linear-gradient(90deg, #fff 0%, #e0e0e0 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}

.logo-highlight {
  background: linear-gradient(90deg, #4b4bff 0%, #6b6bff 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  font-weight: 600;
}

.collapse-btn {
  background: none;
  border: none;
  color: #666;
  padding: 8px;
  cursor: pointer;
  transition: all 0.2s;
  border-radius: 6px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.collapse-btn:hover {
  color: #fff;
  background: rgba(255, 255, 255, 0.1);
}

.agents-list {
  padding: 1rem 0;
  overflow-y: auto;
}

.agent-item {
  display: flex;
  align-items: center;
  padding: 0.8rem 1rem;
  cursor: pointer;
  transition: background-color 0.2s;
  gap: 0.8rem;
}

.agent-item:hover {
  background-color: #363636;
}

.agent-item.active {
  background-color: #4a4eff33;
}

.agent-icon {
  width: 24px;
  height: 24px;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.2rem;
}

.agent-name {
  font-size: 0.9rem;
  color: #fff;
}

.new-chat-btn {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 8px;
  margin: 0 16px;
  padding: 8px 12px;
  font-size: 13px;
  color: #fff;
  background-color: #4b4bff;
  border: none;
  border-radius: 6px;
  cursor: pointer;
  transition: all 0.2s ease;
}

.new-chat-btn:hover {
  background-color: #3a3aff;
}

.new-chat-btn svg {
  width: 14px;
  height: 14px;
  color: #fff;
  opacity: 1;
}

/* 输入框容器样式 */
.input-wrapper {
  width: 100%;
  background-color: #2d2d2d;
  border-radius: 25px;
  padding: 12px 16px;
}

.chat-input-field {
  width: 100%;
  display: block;
  background: none;
  border: none;
  color: #fff;
  font-size: 14px;
  outline: none;
  padding: 8px 0;
  min-height: 24px;
  max-height: 160px;
  line-height: 1.5;
  font-family: inherit;
  resize: none;
  overflow-y: hidden;
  white-space: pre-wrap;
  word-break: break-word;
  margin-bottom: 4px;
}

.chat-input-field::placeholder {
  color: #666;
}

/* 按钮组样式 */
.button-group {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-top: 8px;
}

.left-buttons, .right-buttons {
  display: flex;
  gap: 8px;
  align-items: center;
}

.tool-btn {
  display: flex;
  align-items: center;
  gap: 6px;
  background: none;
  border: none;
  color: #888;
  padding: 4px 8px;
  font-size: 14px;
  cursor: pointer;
  transition: all 0.2s;
  border-radius: 4px;
}

.tool-btn:hover {
  color: #fff;
  background: rgba(75, 75, 255, 0.1);
}

.tool-btn-active {
  color: #4b4bff !important;
  background: rgba(75, 75, 255, 0.1);
}

.tool-btn-active:hover {
  background: rgba(75, 75, 255, 0.2);
}

.send-btn {
  background: none;
  border: none;
  padding: 8px;
  cursor: pointer;
  color: #666;
  display: flex;
  align-items: center;
  justify-content: center;
  transition: all 0.2s;
}

.send-btn:disabled {
  cursor: not-allowed;
  opacity: 0.5;
}

.send-btn-active {
  color: #4b4bff;
}

.send-btn-active:hover {
  color: #3a3aff;
}

.send-btn .icon {
  width: 16px;
  height: 16px;
}

/* 空状态样式调整 */
.empty-state {
  display: flex;
  justify-content: center;
  align-items: center;
  height: 100%;
  padding: 1rem;
}

.empty-state-content {
  background: none;
  padding: 0;
  box-shadow: none;
  width: 100%;
  max-width: 600px;
}

.empty-state-content h3 {
  color: #fff;
  font-size: 1rem;
  margin-bottom: 0.3rem;
}

.empty-state-content p {
  color: #666;
  font-size: 0.9rem;
  margin-bottom: 1.5rem;
}

.empty-state-content .input-wrapper {
  margin-top: 0;
}

/* 工具提示样式 */
.tool-btn .tooltip {
  position: absolute;
  bottom: 100%;
  left: 50%;
  transform: translateX(-50%);
  background-color: #4a4a4a;
  color: #fff;
  padding: 0.3rem 0.6rem;
  border-radius: 4px;
  font-size: 0.8rem;
  white-space: nowrap;
  opacity: 0;
  visibility: hidden;
  transition: all 0.2s;
  margin-bottom: 0.5rem;
  pointer-events: none;
}

.tool-btn:hover .tooltip {
  opacity: 1;
  visibility: visible;
}

.tool-btn .tooltip::after {
  content: '';
  position: absolute;
  top: 100%;
  left: 50%;
  transform: translateX(-50%);
  border-width: 4px;
  border-style: solid;
  border-color: #4a4a4a transparent transparent transparent;
}

/* 修改空状态下的输入框样式 */
.empty-state-content .input-wrapper {
  margin-top: 1.5rem;
  width: 100%;
}

/* 修改历史聊天列表样式 */
.chat-history {
  flex: 1;
  overflow-y: auto;
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.history-list {
  margin-top: 16px;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.history-item {
  padding: 12px 16px;
  cursor: pointer;
  transition: all 0.2s ease;
  background-color: transparent;
  border-radius: 0;
}

.history-item:hover {
  background-color: #2d2d2d;
}

.history-item.active {
  background-color: #343541;
  border-left: none;
}

.history-content {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.history-title {
  color: #ececf1;
  font-size: 13px;
  line-height: 1.4;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.history-time {
  color: #666;
  font-size: 12px;
}

/* Markdown 样式优化 */
:deep(.message-content) {
  color: #fff;
  font-size: 14px;
  line-height: 1.6;

  h1, h2, h3, h4, h5, h6 {
    color: #fff;
    margin: 1em 0;
  }

  p {
    color: #fff;
    margin: 0.5em 0;
  }

  a {
    text-decoration: none;
    transition: all 0.2s ease;
  }

  a:hover {
    text-decoration: underline;
    opacity: 0.8;
  }

  ul, ol {
    color: #fff;
    margin: 0.5em 0;
    padding-left: 2em;
  }

  li {
    margin: 0.25em 0;
  }

  blockquote {
    margin: 1em 0;
    padding: 1em;
    background: rgba(51, 51, 51, 0.6);
    border-left: 4px solid #4b4bff;
    border-radius: 4px;
    color: #666;
  }

  blockquote strong {
    color: #4b4bff;
  }
}

/* 修改展开按钮样式 */
.expand-btn {
  position: fixed;
  left: 0;
  top: 50%;
  transform: translateY(-50%);
  background: none;
  border: none;
  color: #666;
  padding: 8px;
  cursor: pointer;
  transition: all 0.2s;
  z-index: 100;
  display: flex;
  align-items: center;
  justify-content: center;
}

.expand-btn:hover {
  color: #fff;
}

.thinking-process {
  background: rgba(75, 75, 255, 0.05);
  border: 1px solid rgba(75, 75, 255, 0.1);
  border-radius: 8px;
  padding: 16px;
  margin-bottom: 16px;
}

.thinking-header {
  color: #4b4bff;
  font-size: 14px;
  font-weight: 500;
  margin-bottom: 8px;
}

.thinking-content {
  color: #888;
  font-size: 14px;
  line-height: 1.6;
}

.response-content {
  color: #fff;
  font-size: 14px;
  line-height: 1.6;
}

/* 在已有样式中添加 */
.file-info-container {
  margin-top: 12px;
  padding: 12px;
  background: rgba(75, 75, 255, 0.05);
  border: 1px solid rgba(75, 75, 255, 0.1);
  border-radius: 8px;
}

.file-info-header {
  color: #4b4bff;
  font-size: 14px;
  font-weight: 500;
  margin-bottom: 8px;
}

.file-info-content {
  color: #fff;
  font-size: 14px;
  line-height: 1.6;
}

.file-info-content p {
  margin: 4px 0;
}

/* 文件消息样式 */
:deep(.file-message) {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px;
  background: rgba(75, 75, 255, 0.05);
  border: 1px solid rgba(75, 75, 255, 0.1);
  border-radius: 8px;
  margin: 8px 0;
}

:deep(.file-message.error) {
  background: rgba(255, 75, 75, 0.05);
  border-color: rgba(255, 75, 75, 0.1);
}

:deep(.file-icon) {
  font-size: 24px;
}

:deep(.file-info) {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

:deep(.file-name) {
  color: #fff;
  font-size: 14px;
  font-weight: 500;
}

:deep(.file-status) {
  color: #4b4bff;
  font-size: 12px;
}

:deep(.file-message.error .file-status) {
  color: #ff4b4b;
}

.upload-status-container {
  margin-bottom: 16px;
}

.upload-status {
  background: #2d2d2d;
  border-radius: 8px;
  overflow: hidden;
}

.upload-header {
  padding: 12px 16px;
  color: #fff;
  font-size: 14px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.1);
}

.upload-content {
  padding: 12px 16px;
}

.upload-file {
  display: flex;
  align-items: center;
  gap: 12px;
}

.file-icon {
  width: 32px;
  height: 32px;
}

.file-info {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.file-name {
  color: #fff;
  font-size: 14px;
  font-weight: 500;
}

.file-status {
  color: #888;
  font-size: 12px;
}

/* 文件上传消息样式 */
:deep(.cefa5c26) {
  background: #2d2d2d;
  border-radius: 6px;
  overflow: hidden;
  margin-bottom: 8px;
  box-shadow: 0 -4px 12px rgba(0, 0, 0, 0.1);
  width: 220px;
  z-index: 11;
  position: relative;  /* 将相对定位移到父容器 */
}

:deep(.ca114c67) {
  display: none;
}

:deep(.cd190a50) {
  display: flex;
  align-items: center;
  gap: 12px;
}

:deep(.d2d04dae) {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 10px;
}

:deep(.aea7ca45) {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

:deep(.f3a54b52) {
  color: #fff;
  font-size: 13px;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  max-width: 120px;  /* 减小文件名显示宽度 */
}

:deep(.ee357eab) {
  color: #888;
  font-size: 11px;
}

:deep(.error-message) {
  color: #ff4b4b;
  padding: 12px;
  background: rgba(255, 75, 75, 0.1);
  border: 1px solid rgba(255, 75, 75, 0.3);
  border-radius: 8px;
  margin: 8px 0;
}

:deep(.header-content) {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

:deep(.file-delete-btn) {
  background: none;
  border: none;
  color: #666;
  padding: 3px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 4px;
  transition: all 0.2s;
  position: absolute;  /* 保持绝对定位 */
  top: 4px;
  right: 4px;
  z-index: 12;  /* 确保按钮始终在最上层 */
}

:deep(.file-delete-btn:hover) {
  color: #ff4b4b;
  background: rgba(255, 75, 75, 0.1);
}

:deep(.ds-icon) {
  svg {
    &[data-type="pdf"] path {
      fill: #F8CA27;
    }
    &[data-type="doc"] path, &[data-type="docx"] path {
      fill: #4B8BF4;
    }
    &[data-type="xls"] path, &[data-type="xlsx"] path {
      fill: #34A853;
    }
    &[data-type="ppt"] path, &[data-type="pptx"] path {
      fill: #EA4335;
    }
    &[data-type="txt"] path {
      fill: #9AA0A6;
    }
    &[data-type="image"] path {
      fill: #4B8BF4;
    }
  }
}

:deep(.ds-icon.b3a5d6c1) {
  font-size: 24px;  /* 减小图标大小 */
  width: 24px;
  height: 24px;
}

.logout-btn {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px 12px;
  background: none;
  border: none;
  color: #666;
  cursor: pointer;
  transition: all 0.2s;
}

.logout-btn:hover {
  color: #ff4b4b;
}

.history-title {
  font-size: 14px;
  color: #fff;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  max-width: 180px;  /* 限制宽度，防止标题太长 */
}

.history-time {
  font-size: 12px;
  color: #888;
}

.history-item {
  padding: 12px;
  cursor: pointer;
  transition: background-color 0.2s;
  border-radius: 6px;
  margin: 4px 0;
}

.history-item:hover {
  background-color: rgba(255, 255, 255, 0.1);
}

.history-item.active {
  background-color: rgba(75, 75, 255, 0.2);
}

.history-actions {
  display: flex;
  gap: 8px;
}

.action-btn {
  background: none;
  border: none;
  color: #666;
  cursor: pointer;
  transition: all 0.2s;
  border-radius: 4px;
}

.action-btn:hover {
  background: rgba(255, 255, 255, 0.1);
}

.rename-btn {
  display: flex;
  align-items: center;
  gap: 8px;
}

.history-delete-btn {
  display: flex;
  align-items: center;
  gap: 8px;
}

/* 对话框样式 */
.modal-overlay {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background-color: rgba(0, 0, 0, 0.5);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 1000;
}

.modal-content {
  background-color: #2d2d2d;
  border-radius: 8px;
  padding: 20px;
  width: 100%;
  max-width: 400px;
  box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
}

.app-container.light .modal-content {
  background-color: #ffffff;
  color: #333333;
}

.modal-content h3 {
  margin-bottom: 16px;
  font-size: 18px;
  font-weight: 500;
}

.modal-content p {
  margin-bottom: 20px;
  color: #aaa;
}

.app-container.light .modal-content p {
  color: #666;
}

.rename-input {
  width: 100%;
  padding: 10px;
  border: 1px solid #555;
  background-color: #333;
  color: #fff;
  border-radius: 4px;
  font-size: 14px;
  margin-bottom: 20px;
}

.app-container.light .rename-input {
  background-color: #f5f5f5;
  color: #333;
  border-color: #ddd;
}

.modal-actions {
  display: flex;
  justify-content: flex-end;
  gap: 12px;
}

button.cancel-btn {
  background-color: transparent;
  border: 1px solid #555;
  color: #aaa;
  padding: 8px 16px;
  border-radius: 4px;
  cursor: pointer;
  font-size: 14px;
  transition: all 0.2s;
}

button.cancel-btn:hover {
  background-color: rgba(255, 255, 255, 0.1);
}

button.confirm-btn {
  background-color: #0070f3;
  border: none;
  color: white;
  padding: 8px 16px;
  border-radius: 4px;
  cursor: pointer;
  font-size: 14px;
  transition: all 0.2s;
}

button.confirm-btn:hover {
  background-color: #0051b3;
}

button.confirm-delete-btn {
  background-color: #e53e3e;
  border: none;
  color: white;
  padding: 8px 16px;
  border-radius: 4px;
  cursor: pointer;
  font-size: 14px;
  transition: all 0.2s;
}

button.confirm-delete-btn:hover {
  background-color: #c53030;
}

.app-container.light button.cancel-btn {
  border-color: #ddd;
  color: #666;
}

.app-container.light button.cancel-btn:hover {
  background-color: rgba(0, 0, 0, 0.05);
}

/* APG验证过程样式 */
:deep(.message-wrapper) {
  display: flex;
  flex-direction: column;
  gap: 16px;
  width: 100%;
}

:deep(.thinking-process) {
  background: rgba(75, 75, 255, 0.05);
  border-radius: 8px;
  padding: 2px;
  margin-bottom: 16px;
  position: relative;
}

:deep(.thinking-content) {
  font-size: 14px;
  line-height: 1.6;
  overflow: auto;
  padding: 0;
}

:deep(.thinking-content blockquote) {
  margin: 0;
  padding: 16px;
  background: rgba(51, 51, 51, 0.4);
  border-left: 4px solid #4b4bff;
  border-radius: 0 8px 8px 0;
  color: #e0e0e0;
}

:deep(.thinking-content strong) {
  color: #4b4bff;
  font-weight: 600;
  display: block;
  margin-bottom: 8px;
}

:deep(.thinking-content p) {
  margin: 8px 0;
  color: #e0e0e0;
}

:deep(.thinking-content code) {
  background: rgba(75, 75, 255, 0.1);
  padding: 2px 4px;
  border-radius: 4px;
  color: #e0e0e0;
  font-family: monospace;
}

:deep(.thinking-content pre) {
  background: rgba(51, 51, 51, 0.6);
  padding: 12px;
  border-radius: 4px;
  overflow-x: auto;
  margin: 10px 0;
}

:deep(.thinking-content pre code) {
  background: transparent;
  padding: 0;
}

:deep(.message-text) {
  font-size: 14px;
  line-height: 1.6;
}

/* Fresh minimal theme overrides */
.app-container,
.app-container.light {
  background: var(--bg);
  color: var(--text);
}

.app-container.apg-panel-split .chat-container {
  margin-right: var(--apg-panel-width, 50vw);
}

.app-container.apg-panel-fullscreen .chat-container {
  margin-right: 100vw;
}

.sidebar {
  background: var(--bg-elev);
  border-right: 1px solid var(--border);
  box-shadow: 6px 0 20px rgba(15, 23, 42, 0.05);
  overflow: hidden;
  min-width: 0;
}

.sidebar.sidebar-collapsed {
  border-right: none;
  box-shadow: none;
}

.sidebar-header {
  border-bottom: 1px solid var(--border);
}

.logo-text {
  color: var(--text);
  font-family: "Fraunces", "Noto Serif SC", serif;
  letter-spacing: 0.5px;
  background: none;
  -webkit-text-fill-color: currentColor;
}

.logo-highlight {
  color: var(--accent);
  background: none;
  -webkit-text-fill-color: currentColor;
}

.user-menu {
  color: var(--text);
}

.user-text {
  color: var(--text);
}

.user-section {
  position: relative;
  overflow: visible;
}

.user-dropdown {
  position: absolute;
  bottom: calc(100% + 8px);
  left: 8px;
  right: 8px;
  margin: 0;
  z-index: 1200;
  background: var(--bg-elev);
  border: 1px solid var(--border);
  border-radius: 10px;
  box-shadow: var(--shadow-soft);
}

.menu-item {
  color: var(--text);
}

.menu-item:hover {
  background: rgba(15, 23, 42, 0.06);
}

.chat-container {
  background: var(--bg-soft);
  color: var(--text);
  scrollbar-color: rgba(15, 23, 42, 0.18) transparent;
}

.chat-container::-webkit-scrollbar-track {
  background: transparent;
}

.chat-container::-webkit-scrollbar-thumb {
  background-color: rgba(15, 23, 42, 0.18);
  border: 2px solid transparent;
}

.chat-content {
  background: var(--bg-soft);
}

.chat-history {
  background: var(--bg-soft);
}

.welcome-message h2 {
  color: var(--text);
}

.welcome-message p {
  color: var(--text-muted);
}

.history-item {
  border-radius: 12px;
  border: 1px solid transparent;
  transition: all 0.2s ease;
}

.history-item-main {
  display: flex;
  align-items: center;
  gap: 8px;
}

.history-item:hover {
  background: rgba(15, 23, 42, 0.04);
  border-color: rgba(15, 23, 42, 0.08);
}

.history-item.active {
  background: rgba(28, 179, 155, 0.12);
  border-color: rgba(28, 179, 155, 0.35);
  color: var(--text);
}

.history-title {
  color: var(--text);
}

.history-time {
  color: var(--text-muted);
}

.history-content {
  flex: 1;
  min-width: 0;
}

.history-actions {
  display: flex;
  align-items: center;
  gap: 6px;
  opacity: 0;
  transition: opacity 0.2s ease;
}

.history-item:hover .history-actions,
.history-item.active .history-actions {
  opacity: 1;
}

.history-action-btn {
  width: 26px;
  height: 26px;
  border: 1px solid transparent;
  border-radius: 8px;
  background: transparent;
  color: var(--text-muted);
  display: flex;
  align-items: center;
  justify-content: center;
  cursor: pointer;
  transition: all 0.2s ease;
}

.history-action-btn:hover {
  color: var(--text);
  background: rgba(15, 23, 42, 0.06);
  border-color: var(--border);
}

.history-delete-btn:hover {
  color: #ef4444;
}

.new-chat-btn {
  background: var(--accent);
  color: #ffffff;
  border-radius: 10px;
  box-shadow: 0 10px 22px rgba(28, 179, 155, 0.18);
}

.new-chat-btn:hover {
  background: var(--accent-strong);
}

.chat-input-container {
  background: transparent;
  border-top: none;
  box-shadow: none;
}

.app-container.apg-panel-split .chat-input-container {
  left: calc(50% + 130px - (var(--apg-panel-width, 50vw) / 2));
}

.app-container.apg-panel-split .sidebar-collapsed ~ .chat-container .chat-input-container {
  left: calc(50% - (var(--apg-panel-width, 50vw) / 2));
}

.chat-input-container::before {
  content: none;
}

.chat-input {
  background: transparent;
}

.input-wrapper {
  background-color: var(--bg-elev);
  border: 1px solid var(--border);
  border-radius: 16px;
  box-shadow: var(--shadow-soft);
}

.graph-panel-open-btn {
  position: fixed;
  right: 20px;
  bottom: 22px;
  z-index: 1150;
  border: 1px solid var(--border);
  background: var(--bg-elev);
  color: var(--text);
  border-radius: 10px;
  padding: 8px 12px;
  font-size: 13px;
  cursor: pointer;
  box-shadow: var(--shadow-soft);
}

.graph-panel-open-btn:hover {
  background: rgba(15, 23, 42, 0.06);
}

@media (max-width: 1100px) {
  .app-container.apg-panel-split .chat-container {
    margin-right: 100vw;
  }

  .app-container.apg-panel-split .chat-input-container {
    left: calc(50% + 130px - 50vw);
  }

  .app-container.apg-panel-split .sidebar-collapsed ~ .chat-container .chat-input-container {
    left: 0;
    transform: none;
  }
}

.chat-input-field {
  color: var(--text);
}

.chat-input-field::placeholder {
  color: var(--text-muted);
}

.tool-btn {
  color: var(--text-muted);
  border-radius: 999px;
}

.tool-btn:hover {
  color: var(--text);
  background: rgba(15, 23, 42, 0.06);
}

.tool-btn-active {
  color: var(--accent) !important;
  background: var(--accent-soft);
}

.send-btn {
  color: var(--text-muted);
}

.send-btn-active {
  color: var(--accent);
}

.send-btn-active:hover {
  color: var(--accent-strong);
}

.message {
  border-radius: 16px;
}

.user-message,
.assistant-message {
  background: transparent;
}

.assistant-message .message-content {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  box-shadow: var(--shadow-soft);
  color: var(--text);
  border-radius: 14px;
  padding: 12px 14px;
}

.user-message .message-content {
  background: #ffffff;
  border: 1px solid var(--border);
  box-shadow: var(--shadow-soft);
  color: var(--text);
  border-radius: 14px;
  padding: 12px 14px;
}

.assistant-message .message-avatar {
  color: var(--accent);
}

.user-message .message-avatar {
  color: var(--text);
}

.user-avatar,
.message-avatar {
  overflow: hidden;
  border-radius: 999px;
}

.user-avatar img,
.message-avatar img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

:deep(.message-content),
:deep(.message-content p),
:deep(.message-content li),
:deep(.message-content ul),
:deep(.message-content ol),
:deep(.message-content h1),
:deep(.message-content h2),
:deep(.message-content h3),
:deep(.message-content h4),
:deep(.message-content h5),
:deep(.message-content h6) {
  color: var(--text);
}

.modal-overlay {
  background: rgba(15, 23, 42, 0.35);
  backdrop-filter: blur(6px);
}

.modal-content {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  box-shadow: var(--shadow);
  color: var(--text);
}

.rename-input {
  background: var(--bg-soft);
  border: 1px solid var(--border);
  color: var(--text);
}

button.cancel-btn {
  background: rgba(15, 23, 42, 0.06);
  color: var(--text);
}

button.confirm-btn {
  background: var(--accent);
  color: #ffffff;
}

button.confirm-btn:hover {
  background: var(--accent-strong);
}

button.confirm-delete-btn {
  background: #ef4444;
  color: #ffffff;
}

button.confirm-delete-btn:hover {
  background: #dc2626;
}

:deep(.thinking-content) {
  color: var(--text);
}

:deep(.thinking-content p) {
  color: var(--text);
}

:deep(.thinking-content strong) {
  color: var(--accent);
}

:deep(.thinking-content code) {
  background: rgba(15, 23, 42, 0.06);
  color: var(--text);
}

:deep(.thinking-content pre) {
  background: rgba(15, 23, 42, 0.04);
}

.thinking-process,
.file-info-container,
.upload-status-container {
  background: var(--bg-elev);
  border: 1px solid var(--border);
  box-shadow: var(--shadow-soft);
  color: var(--text);
}

.thinking-header,
.file-info-header,
.upload-header {
  color: var(--text);
}

.file-info-content p,
.upload-content,
.upload-file,
.file-info {
  color: var(--text-muted);
}

:deep(.file-message) {
  color: var(--text);
}

:deep(.file-message.error),
:deep(.error-message) {
  color: #ef4444;
}

.manage-kb-btn {
  margin: 0 16px;
  margin-top: 8px;
  border: 1px solid var(--border);
  background: var(--bg-elev);
  color: var(--text);
  border-radius: 10px;
  padding: 8px 12px;
  font-size: 13px;
  cursor: pointer;
  transition: all 0.2s ease;
}

.manage-kb-btn:hover {
  background: rgba(15, 23, 42, 0.06);
}

.rag-kb-tip {
  display: flex;
  align-items: center;
  gap: 8px;
}

.kb-tip-link {
  border: none;
  background: rgba(15, 23, 42, 0.06);
  color: var(--accent);
  border-radius: 999px;
  padding: 3px 9px;
  font-size: 12px;
  cursor: pointer;
}

.kb-picker-modal {
  max-width: 420px;
}

.kb-picker-select {
  width: 100%;
  margin-bottom: 16px;
  border: 1px solid var(--border);
  border-radius: 10px;
  background: var(--bg-soft);
  color: var(--text);
  padding: 10px;
  font-size: 14px;
}
</style>
