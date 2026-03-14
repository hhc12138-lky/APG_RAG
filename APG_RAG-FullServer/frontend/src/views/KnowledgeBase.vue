<template>
  <div class="kb-page">
    <div class="kb-bg-orb kb-bg-orb-a"></div>
    <div class="kb-bg-orb kb-bg-orb-b"></div>

    <aside class="kb-nav">
      <div class="brand-block">
        <div class="brand-title">APG-RAG</div>
        <div class="brand-subtitle">Knowledge Studio</div>
      </div>

      <button class="nav-btn" @click="goHome">返回对话</button>

      <div class="active-kb-card">
        <div class="active-kb-label">当前问答知识库</div>
        <div class="active-kb-name">{{ activeKnowledgeBaseName || '未设置' }}</div>
      </div>
    </aside>

    <main class="kb-main">
      <header class="kb-header">
        <div>
          <h1>知识库工作台</h1>
          <p>统一管理知识库与文档，问答时可直接复用。</p>
        </div>
        <div class="kb-header-actions">
          <button class="primary-btn" @click="createKnowledgeBase">新建知识库</button>
          <button
            class="secondary-btn"
            :disabled="!selectedKnowledgeBaseId || isUploading"
            @click="triggerUpload"
          >
            {{ isUploading ? '上传中...' : '上传 md/txt' }}
          </button>
        </div>
      </header>

      <section class="kb-content-grid">
        <article class="kb-card">
          <div class="card-title-row">
            <h2>知识库列表</h2>
            <span class="count-pill">{{ knowledgeBases.length }}</span>
          </div>

          <div v-if="!knowledgeBases.length" class="empty-block">
            还没有知识库，先创建一个。
          </div>

          <div v-else class="kb-list">
            <div
              v-for="kb in knowledgeBases"
              :key="kb.id"
              class="kb-item"
              :class="{ 'kb-item-active': kb.id === selectedKnowledgeBaseId }"
              @click="selectKnowledgeBase(kb.id)"
            >
              <div class="kb-item-main">
                <div class="kb-item-name">{{ kb.name }}</div>
                <div class="kb-item-meta">{{ kb.document_count }} 个文档</div>
              </div>
              <div class="kb-item-actions">
                <button
                  class="kb-action-btn"
                  :class="{ 'kb-action-btn-active': kb.id === activeKnowledgeBaseId }"
                  @click.stop="setActiveKnowledgeBase(kb.id)"
                >
                  {{ kb.id === activeKnowledgeBaseId ? '用于问答中' : '设为问答' }}
                </button>
                <button class="kb-action-btn kb-action-btn-danger" @click.stop="deleteKnowledgeBase(kb.id)">
                  删除
                </button>
              </div>
            </div>
          </div>
        </article>

        <article class="kb-card">
          <div class="card-title-row">
            <h2>文档列表</h2>
            <span class="count-pill">{{ documents.length }}</span>
          </div>

          <div v-if="!selectedKnowledgeBaseId" class="empty-block">
            请选择左侧知识库后查看文档。
          </div>
          <div v-else-if="!documents.length" class="empty-block">
            当前知识库暂无文档，点击右上角上传。
          </div>
          <div v-else class="doc-list">
            <div v-for="doc in documents" :key="doc.id" class="doc-item">
              <div class="doc-main">
                <div class="doc-name">{{ doc.file_name }}</div>
                <div class="doc-meta">{{ formatFileSize(doc.file_size) }}</div>
              </div>
              <button class="doc-delete-btn" @click="deleteDocument(doc.id)">删除</button>
            </div>
          </div>
        </article>
      </section>
    </main>

    <input
      ref="fileInputRef"
      type="file"
      accept=".md,.txt,text/markdown,text/plain"
      multiple
      style="display: none"
      @change="handleFileUpload"
    />
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { useRouter } from 'vue-router'
import { ApiService, AuthService, type KnowledgeBase, type KnowledgeBaseDocument } from '../services/api'

const ACTIVE_KB_STORAGE_KEY = 'active_kb_id'

const router = useRouter()
const fileInputRef = ref<HTMLInputElement | null>(null)
const knowledgeBases = ref<KnowledgeBase[]>([])
const selectedKnowledgeBaseId = ref<number | null>(null)
const activeKnowledgeBaseId = ref<number | null>(null)
const documents = ref<KnowledgeBaseDocument[]>([])
const isUploading = ref(false)

const activeKnowledgeBaseName = computed(() => {
  if (!activeKnowledgeBaseId.value) return ''
  return knowledgeBases.value.find((item) => item.id === activeKnowledgeBaseId.value)?.name || ''
})

const extractErrorMessage = (error: unknown, fallback: string): string => {
  if (!(error instanceof Error)) return fallback
  const raw = error.message?.trim()
  if (!raw) return fallback
  try {
    const parsed = JSON.parse(raw)
    if (typeof parsed?.detail === 'string' && parsed.detail.trim()) return parsed.detail.trim()
    if (typeof parsed?.message === 'string' && parsed.message.trim()) return parsed.message.trim()
  } catch {
    // ignore
  }
  return raw
}

const formatFileSize = (bytes: number) => {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

const goHome = () => {
  router.push('/')
}

const loadKnowledgeBases = async () => {
  knowledgeBases.value = await ApiService.getKnowledgeBases()
  const savedActiveId = Number(localStorage.getItem(ACTIVE_KB_STORAGE_KEY))
  const hasSaved = Number.isFinite(savedActiveId) && savedActiveId > 0

  if (hasSaved && knowledgeBases.value.some((item) => item.id === savedActiveId)) {
    activeKnowledgeBaseId.value = savedActiveId
  } else {
    activeKnowledgeBaseId.value = null
  }

  if (
    selectedKnowledgeBaseId.value &&
    knowledgeBases.value.some((item) => item.id === selectedKnowledgeBaseId.value)
  ) {
    return
  }

  if (activeKnowledgeBaseId.value) {
    selectedKnowledgeBaseId.value = activeKnowledgeBaseId.value
    return
  }

  selectedKnowledgeBaseId.value = knowledgeBases.value.length ? knowledgeBases.value[0].id : null
}

const loadDocuments = async () => {
  if (!selectedKnowledgeBaseId.value) {
    documents.value = []
    return
  }
  documents.value = await ApiService.getKnowledgeBaseDocuments(selectedKnowledgeBaseId.value)
}

const createKnowledgeBase = async () => {
  const name = window.prompt('请输入知识库名称')
  if (!name || !name.trim()) return
  try {
    const created = await ApiService.createKnowledgeBase(name.trim())
    await loadKnowledgeBases()
    selectedKnowledgeBaseId.value = created.id
    await loadDocuments()
  } catch (error) {
    alert(`创建知识库失败：${extractErrorMessage(error, '请稍后重试。')}`)
  }
}

const deleteKnowledgeBase = async (knowledgeBaseId: number) => {
  if (!window.confirm('确认删除该知识库及其全部文档吗？')) return
  try {
    await ApiService.deleteKnowledgeBase(knowledgeBaseId)
    if (activeKnowledgeBaseId.value === knowledgeBaseId) {
      localStorage.removeItem(ACTIVE_KB_STORAGE_KEY)
      activeKnowledgeBaseId.value = null
    }
    await loadKnowledgeBases()
    await loadDocuments()
  } catch (error) {
    alert(`删除知识库失败：${extractErrorMessage(error, '请稍后重试。')}`)
  }
}

const setActiveKnowledgeBase = (knowledgeBaseId: number) => {
  activeKnowledgeBaseId.value = knowledgeBaseId
  localStorage.setItem(ACTIVE_KB_STORAGE_KEY, String(knowledgeBaseId))
}

const triggerUpload = () => {
  fileInputRef.value?.click()
}

const handleFileUpload = async (event: Event) => {
  const input = event.target as HTMLInputElement
  if (!input.files?.length || !selectedKnowledgeBaseId.value) return
  isUploading.value = true
  try {
    for (const file of input.files) {
      const lower = file.name.toLowerCase()
      if (!lower.endsWith('.md') && !lower.endsWith('.txt')) {
        throw new Error(`仅支持 .md/.txt 文件：${file.name}`)
      }
      await ApiService.uploadKnowledgeBaseDocument(selectedKnowledgeBaseId.value, file)
    }
    await loadKnowledgeBases()
    await loadDocuments()
  } catch (error) {
    alert(`上传失败：${extractErrorMessage(error, '请检查配置后重试。')}`)
  } finally {
    isUploading.value = false
    input.value = ''
  }
}

const deleteDocument = async (documentId: number) => {
  if (!selectedKnowledgeBaseId.value) return
  try {
    await ApiService.deleteKnowledgeBaseDocument(selectedKnowledgeBaseId.value, documentId)
    await loadKnowledgeBases()
    await loadDocuments()
  } catch (error) {
    alert(`删除文档失败：${extractErrorMessage(error, '请稍后重试。')}`)
  }
}

const selectKnowledgeBase = (knowledgeBaseId: number) => {
  selectedKnowledgeBaseId.value = knowledgeBaseId
}

watch(selectedKnowledgeBaseId, async () => {
  await loadDocuments()
})

onMounted(async () => {
  try {
    await AuthService.getUserInfo()
    await loadKnowledgeBases()
    await loadDocuments()
  } catch (error: any) {
    if (error?.response?.status === 401) {
      await AuthService.logout()
      return
    }
    alert(`加载知识库失败：${extractErrorMessage(error, '请稍后重试。')}`)
  }
})
</script>

<style scoped>
.kb-page {
  position: relative;
  min-height: 100vh;
  display: grid;
  grid-template-columns: 280px minmax(0, 1fr);
  gap: 20px;
  padding: 20px;
  background: linear-gradient(160deg, #f2f8f5 0%, #f8fcff 55%, #f7f7fb 100%);
  overflow: hidden;
}

.kb-bg-orb {
  position: absolute;
  border-radius: 999px;
  filter: blur(2px);
  pointer-events: none;
}

.kb-bg-orb-a {
  width: 260px;
  height: 260px;
  background: radial-gradient(circle, rgba(68, 190, 167, 0.25) 0%, rgba(68, 190, 167, 0) 70%);
  top: -70px;
  right: 30%;
}

.kb-bg-orb-b {
  width: 320px;
  height: 320px;
  background: radial-gradient(circle, rgba(103, 141, 255, 0.16) 0%, rgba(103, 141, 255, 0) 72%);
  right: -100px;
  bottom: -90px;
}

.kb-nav {
  position: relative;
  z-index: 2;
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 20px;
  border-radius: 20px;
  background: rgba(255, 255, 255, 0.78);
  border: 1px solid rgba(18, 41, 33, 0.08);
  box-shadow: 0 18px 40px rgba(15, 35, 30, 0.08);
  backdrop-filter: blur(10px);
}

.brand-block {
  margin-bottom: 6px;
}

.brand-title {
  font-size: 24px;
  font-weight: 700;
  letter-spacing: 0.4px;
  color: #0f2f29;
}

.brand-subtitle {
  margin-top: 4px;
  font-size: 12px;
  color: #5b7d75;
}

.nav-btn {
  width: 100%;
  border: 1px solid #d6e7de;
  background: #ffffff;
  color: #244941;
  border-radius: 12px;
  padding: 11px 12px;
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  transition: all 0.2s ease;
}

.nav-btn:hover {
  transform: translateY(-1px);
  box-shadow: 0 10px 18px rgba(44, 95, 84, 0.12);
}

.active-kb-card {
  margin-top: auto;
  border-radius: 14px;
  padding: 14px;
  background: #f3faf6;
  border: 1px solid #d8eee4;
}

.active-kb-label {
  font-size: 12px;
  color: #5f8378;
}

.active-kb-name {
  margin-top: 6px;
  font-size: 14px;
  font-weight: 700;
  color: #214740;
  word-break: break-word;
}

.kb-main {
  position: relative;
  z-index: 2;
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.kb-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  padding: 22px 24px;
  border-radius: 20px;
  border: 1px solid rgba(20, 54, 45, 0.08);
  background: rgba(255, 255, 255, 0.85);
  box-shadow: 0 18px 36px rgba(19, 43, 37, 0.08);
}

.kb-header h1 {
  margin: 0;
  font-size: 30px;
  line-height: 1.1;
  color: #173932;
}

.kb-header p {
  margin: 8px 0 0;
  font-size: 14px;
  color: #5a7f74;
}

.kb-header-actions {
  display: flex;
  gap: 10px;
}

.primary-btn,
.secondary-btn {
  border: none;
  border-radius: 12px;
  font-size: 13px;
  font-weight: 700;
  padding: 10px 14px;
  cursor: pointer;
  transition: all 0.2s ease;
}

.primary-btn {
  color: #fff;
  background: linear-gradient(120deg, #2ebc9f 0%, #2da8bd 100%);
  box-shadow: 0 12px 24px rgba(52, 169, 183, 0.3);
}

.secondary-btn {
  color: #255249;
  background: #eaf7f2;
  border: 1px solid #d4ebe1;
}

.primary-btn:hover,
.secondary-btn:hover {
  transform: translateY(-1px);
}

.secondary-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
  transform: none;
}

.kb-content-grid {
  display: grid;
  grid-template-columns: minmax(320px, 0.95fr) minmax(380px, 1.05fr);
  gap: 16px;
  min-height: 0;
}

.kb-card {
  background: rgba(255, 255, 255, 0.9);
  border: 1px solid rgba(20, 54, 45, 0.08);
  border-radius: 18px;
  padding: 16px;
  box-shadow: 0 14px 30px rgba(18, 44, 37, 0.07);
  display: flex;
  flex-direction: column;
  min-height: 0;
}

.card-title-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}

.card-title-row h2 {
  margin: 0;
  font-size: 16px;
  color: #1f433c;
}

.count-pill {
  min-width: 28px;
  text-align: center;
  border-radius: 999px;
  background: #e8f6f1;
  color: #2a695d;
  font-size: 12px;
  font-weight: 700;
  padding: 4px 8px;
}

.empty-block {
  border: 1px dashed #c8dfd4;
  border-radius: 12px;
  background: #f8fcfa;
  color: #709187;
  font-size: 13px;
  padding: 18px;
  text-align: center;
}

.kb-list,
.doc-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
  overflow: auto;
}

.kb-item {
  border: 1px solid #d7e8e0;
  border-radius: 12px;
  background: #fbfefd;
  padding: 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  text-align: left;
  cursor: pointer;
  transition: all 0.2s ease;
}

.kb-item:hover {
  border-color: #add5c8;
  box-shadow: 0 8px 18px rgba(40, 100, 88, 0.12);
}

.kb-item-active {
  border-color: #63bca8;
  background: #f2fbf7;
}

.kb-item-main {
  display: flex;
  flex-direction: column;
  gap: 5px;
  min-width: 0;
}

.kb-item-name {
  font-size: 14px;
  color: #183b34;
  font-weight: 700;
}

.kb-item-meta {
  font-size: 12px;
  color: #6f9287;
}

.kb-item-actions {
  display: flex;
  flex-direction: column;
  align-items: stretch;
  gap: 8px;
  flex-shrink: 0;
  width: 116px;
}

.kb-action-btn {
  border: 1px solid #cde4da;
  background: #f2fbf7;
  color: #2e6b5f;
  border-radius: 10px;
  padding: 9px 12px;
  font-size: 13px;
  cursor: pointer;
  min-width: 108px;
  width: 100%;
  text-align: center;
  font-weight: 700;
  transition: all 0.2s ease;
}

.kb-action-btn:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 14px rgba(44, 101, 88, 0.14);
}

.kb-action-btn-active {
  background: #dff7ef;
  border-color: #9fd9c7;
  color: #176a58;
}

.kb-action-btn-danger {
  background: #fff2f2;
  border-color: #f0c7c7;
  color: #b33f3f;
}

.kb-action-btn-danger:hover {
  box-shadow: 0 6px 14px rgba(179, 63, 63, 0.16);
}

.doc-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  border: 1px solid #d8e8e1;
  background: #fcfffd;
  border-radius: 12px;
  padding: 11px 12px;
}

.doc-main {
  min-width: 0;
}

.doc-name {
  color: #1a3d36;
  font-size: 13px;
  font-weight: 700;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.doc-meta {
  margin-top: 4px;
  color: #729588;
  font-size: 12px;
}

.doc-delete-btn {
  border: none;
  border-radius: 8px;
  background: #fceeee;
  color: #bf4c4c;
  padding: 7px 10px;
  font-size: 12px;
  cursor: pointer;
}

@media (max-width: 1080px) {
  .kb-page {
    grid-template-columns: 1fr;
  }

  .kb-nav {
    flex-direction: row;
    align-items: center;
    flex-wrap: wrap;
  }

  .brand-block {
    width: 100%;
  }

  .active-kb-card {
    margin-top: 0;
    width: 100%;
  }

  .kb-content-grid {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 720px) {
  .kb-page {
    padding: 12px;
    gap: 12px;
  }

  .kb-header {
    flex-direction: column;
  }

  .kb-header-actions {
    width: 100%;
  }

  .primary-btn,
  .secondary-btn {
    flex: 1;
  }
}
</style>
