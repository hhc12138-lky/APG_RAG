<template>
  <aside class="apg-graph-panel" :class="modeClass" :style="panelStyle">
    <div
      v-if="mode === 'split'"
      class="panel-resize-handle"
      title="拖拽调整宽度"
      @mousedown="startResize"
    ></div>

    <header class="panel-header">
      <div class="panel-title-group">
        <h3>APG 迭代图演化</h3>
        <span class="panel-subtitle">
          {{ stepSummary }}
          <span v-if="isRunning" class="running-dot">运行中</span>
        </span>
      </div>
      <div class="panel-actions">
        <button
          class="panel-btn"
          :title="mode === 'split' ? '全屏' : '半屏'"
          @click="emit('set-mode', mode === 'split' ? 'fullscreen' : 'split')"
        >
          {{ mode === 'split' ? '全屏' : '半屏' }}
        </button>
        <button class="panel-btn" title="最小化" @click="emit('minimize')">最小化</button>
      </div>
    </header>

    <div class="panel-toolbar">
      <button class="nav-btn" :disabled="currentStepIndex <= 0" @click="goPrev">上一轮</button>
      <button
        class="nav-btn"
        :disabled="currentStepIndex >= steps.length - 1 || steps.length === 0"
        @click="goNext"
      >
        下一轮
      </button>
      <button class="nav-btn" :disabled="steps.length === 0" @click="fitGraphView(false)">重置视图</button>
      <label class="follow-toggle">
        <input v-model="autoFollow" type="checkbox" />
        跟随最新
      </label>
    </div>

    <section v-if="currentStep" class="iter-plan-card">
      <div class="iter-plan-header">
        <span class="iter-badge">Iter {{ currentStep.iter_num }}</span>
        <span class="action-badge">{{ currentPlanActionType }}</span>
      </div>
      <ul v-if="currentPlanItems.length" class="iter-plan-list">
        <li
          v-for="(item, index) in currentPlanItems"
          :key="`${String(currentStep.iter_num)}-${index}`"
          class="iter-plan-item"
        >
          <span class="item-index">{{ index + 1 }}</span>
          <div class="item-main">
            <div class="item-instruction">{{ formatPlanInstruction(item) }}</div>
            <div v-if="formatPlanMeta(item)" class="item-meta">{{ formatPlanMeta(item) }}</div>
          </div>
        </li>
      </ul>
      <div v-else class="iter-plan-empty">当前轮次无计划子项</div>
      <pre v-if="planRawPreview" class="iter-plan-raw">{{ planRawPreview }}</pre>
    </section>

    <div class="graph-wrapper">
      <div ref="graphContainer" class="graph-container"></div>
      <div v-if="!steps.length" class="empty-state">等待 APG 迭代图数据...</div>
      <div v-else-if="currentNodeCount === 0" class="empty-state">当前轮次暂无可展示图节点</div>
    </div>
  </aside>
</template>

<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { DataSet, Network } from 'vis-network/standalone'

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

interface GraphJson {
  nodes: GraphNodeJson[]
  edges: GraphEdgeJson[]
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
  graph_json: GraphJson
}

const MIN_SPLIT_WIDTH_VW = 28
const MAX_SPLIT_WIDTH_VW = 78
const MAX_AUTO_FIT_SCALE = 0.72
const LEVEL_X_GAP = 320
const LEVEL_Y_GAP = 200
const LEVEL_STAGGER_Y = 56
const LEVEL_X_JITTER = 32

const APG_DEBUG_ENV = String(import.meta.env.VITE_APG_DEBUG_GRAPH ?? '')
  .trim()
  .toLowerCase()

const isTruthyDebugValue = (value: string | null | undefined) => {
  if (!value) return false
  const normalized = value.trim().toLowerCase()
  return normalized === '1' || normalized === 'true' || normalized === 'on' || normalized === 'yes'
}

const isApgDebugEnabled = () => {
  if (isTruthyDebugValue(APG_DEBUG_ENV)) return true
  if (typeof window === 'undefined') return false
  try {
    return isTruthyDebugValue(window.localStorage.getItem('APG_GRAPH_DEBUG'))
  } catch {
    return false
  }
}

const debugLog = (...args: any[]) => {
  if (!isApgDebugEnabled()) return
  console.log('[ApgGraphPanel]', ...args)
}

const debugWarn = (...args: any[]) => {
  if (!isApgDebugEnabled()) return
  console.warn('[ApgGraphPanel]', ...args)
}

const debugError = (...args: any[]) => {
  if (!isApgDebugEnabled()) return
  console.error('[ApgGraphPanel]', ...args)
}

let lastStepLogSignature = ''

const props = defineProps<{
  mode: 'split' | 'fullscreen'
  splitWidthVw: number
  steps: ApgGraphStep[]
  currentStepIndex: number
  isRunning: boolean
}>()

const emit = defineEmits<{
  (e: 'update:currentStepIndex', value: number): void
  (e: 'set-mode', mode: 'split' | 'fullscreen'): void
  (e: 'resize-split', widthVw: number): void
  (e: 'minimize'): void
}>()

const graphContainer = ref<HTMLDivElement | null>(null)
const autoFollow = ref(true)
const isResizing = ref(false)

const modeClass = computed(() => (props.mode === 'fullscreen' ? 'is-fullscreen' : 'is-split'))
const panelStyle = computed(() => {
  if (props.mode === 'fullscreen') {
    return { width: '100vw' }
  }
  return { width: `${props.splitWidthVw}vw` }
})

let network: Network | null = null
let nodesDataSet: DataSet<any> | null = null
let edgesDataSet: DataSet<any> | null = null
let layoutRunToken = 0
let layoutFallbackTimer: number | null = null

const getPhysicsOptions = (enabled: boolean) => ({
  enabled,
  solver: 'barnesHut',
  barnesHut: {
    gravitationalConstant: -20000,
    centralGravity: 0.04,
    springLength: 220,
    springConstant: 0.03,
    damping: 0.42,
    avoidOverlap: 1,
  },
  stabilization: {
    enabled: true,
    iterations: 220,
    updateInterval: 20,
    fit: false,
  },
  minVelocity: 0.65,
  timestep: 0.5,
})

const getContainerMetrics = () => {
  if (!graphContainer.value) return null
  const rect = graphContainer.value.getBoundingClientRect()
  return {
    clientWidth: graphContainer.value.clientWidth,
    clientHeight: graphContainer.value.clientHeight,
    offsetWidth: graphContainer.value.offsetWidth,
    offsetHeight: graphContainer.value.offsetHeight,
    rectWidth: Math.round(rect.width),
    rectHeight: Math.round(rect.height),
  }
}

const currentStep = computed(() => {
  if (!props.steps.length) return null
  const safeIndex = Math.min(Math.max(props.currentStepIndex, 0), props.steps.length - 1)
  return props.steps[safeIndex]
})

const currentNodeCount = computed(() => {
  if (!currentStep.value?.graph_json?.nodes) return 0
  return currentStep.value.graph_json.nodes.length
})

const stepSummary = computed(() => {
  if (!currentStep.value) return '尚无迭代'
  return `Iter ${currentStep.value.iter_num} · ${currentStep.value.action_type} · 共 ${props.steps.length} 步`
})

const currentPlanActionType = computed(() => {
  if (!currentStep.value) return 'unknown'
  return (
    currentStep.value.plan_action_type ??
    currentStep.value.plan_action?.type ??
    currentStep.value.action_type ??
    'unknown'
  )
})

const normalizePlanItems = (items: unknown): ApgPlanItem[] => {
  if (!Array.isArray(items)) return []
  return items.filter((item): item is ApgPlanItem => Boolean(item) && typeof item === 'object')
}

const currentPlanItems = computed<ApgPlanItem[]>(() => {
  if (!currentStep.value) return []
  if (Array.isArray(currentStep.value.plan_items)) return normalizePlanItems(currentStep.value.plan_items)
  if (Array.isArray(currentStep.value.plan_action?.items)) {
    return normalizePlanItems(currentStep.value.plan_action.items)
  }
  return []
})

const planRawPreview = computed(() => {
  if (!currentStep.value?.plan_raw_output) return ''
  if (currentStep.value.action_type !== 'parse_error') return ''
  const raw = String(currentStep.value.plan_raw_output).trim()
  if (!raw) return ''
  return raw.length > 320 ? `${raw.slice(0, 320)}...` : raw
})

const truncateWords = (text: string, wordCount = 3) => {
  const words = text.trim().split(/\s+/)
  const short = words.slice(0, wordCount).join(' ')
  return words.length > wordCount ? `${short}...` : short
}

const normalizeIdList = (value: unknown): string[] => {
  if (Array.isArray(value)) {
    return value.map((item) => String(item)).filter(Boolean)
  }
  if (value == null) return []
  return [String(value)]
}

const formatPlanInstruction = (item: ApgPlanItem) => {
  const instruction = String(item.instruction ?? '').trim()
  if (!instruction) return '(空指令)'
  return instruction.length > 120 ? `${instruction.slice(0, 120)}...` : instruction
}

const formatPlanMeta = (item: ApgPlanItem) => {
  const parentIds = normalizeIdList(item.parent_node_id ?? item.parent_ids)
  const targetId = item.target_node_id ? String(item.target_node_id) : ''
  const nodeId = item.node_id ? String(item.node_id) : ''
  const parts: string[] = []
  if (parentIds.length) parts.push(`parent: ${parentIds.join(', ')}`)
  if (targetId) parts.push(`target: ${targetId}`)
  if (nodeId) parts.push(`node: ${nodeId}`)
  return parts.join(' | ')
}

const buildNodeLabel = (node: GraphNodeJson, truncated: boolean) => {
  const instruction = truncated
    ? truncateWords(String(node.instruction ?? ''), 3)
    : String(node.instruction ?? '')
  const result = truncated ? truncateWords(String(node.result ?? ''), 3) : String(node.result ?? '')
  const lines: string[] = [`<b>ID</b>: ${node.node_id}`, `<b>Type</b>: ${node.node_type}`]
  if (node.node_type === 'Question' && node.status) {
    lines.push(`<b>Status</b>: ${node.status}`)
  }
  lines.push(`<b>Instruction</b>: ${instruction}`)
  lines.push(`<b>Result</b>: ${result}`)
  return lines.join('\n')
}

const getStepData = (index: number) => {
  if (!props.steps.length || index < 0 || index >= props.steps.length) {
    return { nodes: [], edges: [] }
  }

  const step = props.steps[index]
  const prevStep = index > 0 ? props.steps[index - 1] : null
  const currentGraph = step.graph_json || { nodes: [], edges: [] }
  const prevGraph = prevStep?.graph_json || { nodes: [], edges: [] }

  const prevNodeIds = new Set((prevGraph.nodes || []).map((n) => n.node_id))
  const newNodeIds = new Set(
    (currentGraph.nodes || []).map((n) => n.node_id).filter((nodeId) => !prevNodeIds.has(nodeId))
  )

  const prevEdgeKeys = new Set((prevGraph.edges || []).map((e) => `${e.from}->${e.to}`))
  const newEdgeKeys = new Set(
    (currentGraph.edges || [])
      .map((e) => `${e.from}->${e.to}`)
      .filter((edgeKey) => !prevEdgeKeys.has(edgeKey))
  )

  const nodeMap = new Map((currentGraph.nodes || []).map((node) => [node.node_id, node]))
  const nodeLevelCache = new Map<string, number>()
  const nodeLevelVisiting = new Set<string>()

  const resolveNodeLevel = (nodeId: string): number => {
    const cached = nodeLevelCache.get(nodeId)
    if (cached !== undefined) return cached
    if (nodeLevelVisiting.has(nodeId)) return 0
    nodeLevelVisiting.add(nodeId)

    const node = nodeMap.get(nodeId)
    const parentIds = Array.isArray(node?.parent_ids) ? node?.parent_ids : []
    let level = 0
    for (const parentId of parentIds || []) {
      if (!parentId) continue
      if (!nodeMap.has(parentId)) {
        level = Math.max(level, 1)
        continue
      }
      level = Math.max(level, resolveNodeLevel(parentId) + 1)
    }

    nodeLevelVisiting.delete(nodeId)
    nodeLevelCache.set(nodeId, level)
    return level
  }

  const levelGroups = new Map<number, GraphNodeJson[]>()
  for (const node of currentGraph.nodes || []) {
    const level = resolveNodeLevel(node.node_id)
    if (!levelGroups.has(level)) {
      levelGroups.set(level, [])
    }
    levelGroups.get(level)!.push(node)
  }

  const initialPositions = new Map<string, { x: number; y: number }>()
  for (const [level, nodesInLevel] of Array.from(levelGroups.entries()).sort((a, b) => a[0] - b[0])) {
    nodesInLevel.sort((a, b) => a.node_id.localeCompare(b.node_id))
    const centerIndex = (nodesInLevel.length - 1) / 2
    nodesInLevel.forEach((node, index) => {
      const yBase = (index - centerIndex) * LEVEL_Y_GAP
      const yStagger = ((index + level) % 2 === 0 ? -1 : 1) * LEVEL_STAGGER_Y
      const xJitter = ((index % 3) - 1) * LEVEL_X_JITTER
      initialPositions.set(node.node_id, {
        x: level * LEVEL_X_GAP + xJitter,
        y: yBase + yStagger,
      })
    })
  }

  const nodes = (currentGraph.nodes || []).map((node) => {
    const isNew = newNodeIds.has(node.node_id)
    const isRetrieval = node.node_type === 'Retrieval'
    const shortLabel = buildNodeLabel(node, true)
    const fullLabel = buildNodeLabel(node, false)
    const nodeLevel = resolveNodeLevel(node.node_id)
    const pos = initialPositions.get(node.node_id)
    return {
      id: node.node_id,
      label: shortLabel,
      title: fullLabel,
      short_label: shortLabel,
      full_label: fullLabel,
      shape: 'box',
      margin: 10,
      color: isNew
        ? {
            background: isRetrieval ? '#e8f5e9' : '#fff3e0',
            border: '#ff9800',
            highlight: { background: '#ffe0b2', border: '#ff9800' },
          }
        : isRetrieval
        ? {
            background: '#e8f5e9',
            border: '#4caf50',
            highlight: { background: '#c8e6c9', border: '#4caf50' },
          }
        : {
            background: '#ffffff',
            border: '#2b7ce9',
            highlight: { background: '#d2e5ff', border: '#2b7ce9' },
          },
      widthConstraint: { maximum: 460 },
      level: nodeLevel,
      x: pos?.x ?? nodeLevel * LEVEL_X_GAP,
      y: pos?.y ?? 0,
      physics: true,
      is_new: isNew,
    }
  })

  const edges = (currentGraph.edges || []).map((edge) => {
    const edgeKey = `${edge.from}->${edge.to}`
    const isNew = newEdgeKeys.has(edgeKey)
    return {
      from: edge.from,
      to: edge.to,
      arrows: 'to',
      color: { color: isNew ? '#ff9800' : '#94a3b8', highlight: isNew ? '#ff9800' : '#94a3b8' },
      width: isNew ? 3 : 2,
    }
  })

  return { nodes, edges }
}

const updateGraph = async () => {
  await nextTick()
  if (!graphContainer.value) {
    debugWarn('updateGraph skipped: graphContainer is null')
    return
  }

  try {
    const { nodes, edges } = getStepData(props.currentStepIndex)
    const activeStep = currentStep.value
    const stepSignature = [
      props.currentStepIndex,
      activeStep?.iter_num ?? 'none',
      activeStep?.action_type ?? 'none',
      nodes.length,
      edges.length,
    ].join('|')
    if (stepSignature !== lastStepLogSignature) {
      lastStepLogSignature = stepSignature
      debugLog('step summary', {
        stepIndex: props.currentStepIndex,
        stepIter: activeStep?.iter_num ?? null,
        stepAction: activeStep?.action_type ?? null,
        stepsLength: props.steps.length,
        nodesCount: nodes.length,
        edgesCount: edges.length,
        metrics: getContainerMetrics(),
      })
    }

    if (!nodesDataSet) {
      nodesDataSet = new DataSet(nodes)
    } else {
      nodesDataSet.clear()
      nodesDataSet.add(nodes)
    }

    if (!edgesDataSet) {
      edgesDataSet = new DataSet(edges)
    } else {
      edgesDataSet.clear()
      edgesDataSet.add(edges)
    }

    if (!network) {
      debugLog('network init')
      network = new Network(
        graphContainer.value,
        {
          nodes: nodesDataSet,
          edges: edgesDataSet,
        },
        {
          autoResize: true,
          physics: getPhysicsOptions(true),
          layout: {
            improvedLayout: false,
            randomSeed: 44,
          },
          interaction: { hover: true, dragNodes: true, dragView: true, zoomView: true },
          nodes: {
            font: { size: 14, multi: 'html', align: 'left' },
            borderWidth: 2,
            shadow: true,
          },
          edges: {
            arrows: { to: { enabled: true, scaleFactor: 1.1 } },
            smooth: { type: 'continuous', roundness: 0.25 },
          },
        }
      )
      network.on('doubleClick', (params) => {
        const nodeId = params.nodes?.[0]
        if (!nodeId || !nodesDataSet) {
          fitGraphView(true)
          return
        }
        const node = nodesDataSet.get(nodeId) as any
        if (!node) return
        const expanded = Boolean(node.expanded)
        nodesDataSet.update({
          id: nodeId,
          label: expanded ? node.short_label : node.full_label,
          widthConstraint: expanded ? { maximum: 460 } : { maximum: 780 },
          expanded: !expanded,
        })
        runQuickRelayout(true, 120)
      })
    } else {
      network.setData({
        nodes: nodesDataSet,
        edges: edgesDataSet,
      })
    }

    if (network) {
      if (nodes.length > 0) {
        runQuickRelayout(autoFollow.value && props.steps.length > 0)
      } else {
        network.setOptions({ physics: getPhysicsOptions(false) })
      }
    }
  } catch (error) {
    debugError('updateGraph failed', {
      error,
      stepIndex: props.currentStepIndex,
      stepsLength: props.steps.length,
      metrics: getContainerMetrics(),
      step: currentStep.value,
    })
  }
}

const clearLayoutFallbackTimer = () => {
  if (layoutFallbackTimer === null) return
  window.clearTimeout(layoutFallbackTimer)
  layoutFallbackTimer = null
}

const finalizeRelayout = (token: number, fitAfter: boolean) => {
  if (token !== layoutRunToken || !network) return
  clearLayoutFallbackTimer()
  network.setOptions({ physics: getPhysicsOptions(false) })
  if (fitAfter && props.steps.length > 0) {
    fitGraphView(true)
  }
}

const runQuickRelayout = (fitAfter: boolean, iterations = 180) => {
  if (!network) return
  layoutRunToken += 1
  const currentToken = layoutRunToken
  clearLayoutFallbackTimer()
  network.setOptions({ physics: getPhysicsOptions(true) })
  network.once('stabilized', () => finalizeRelayout(currentToken, fitAfter))
  network.stabilize(iterations)
  layoutFallbackTimer = window.setTimeout(() => {
    finalizeRelayout(currentToken, fitAfter)
  }, 520)
}

const fitGraphView = (animated = true) => {
  if (!network || !props.steps.length) return
  network.fit({
    animation: animated ? { duration: 200, easingFunction: 'easeInOutQuad' } : false,
  })
  requestAnimationFrame(() => {
    if (!network) return
    const currentScale = network.getScale()
    if (currentScale > MAX_AUTO_FIT_SCALE) {
      network.moveTo({
        scale: MAX_AUTO_FIT_SCALE,
        animation: animated ? { duration: 160, easingFunction: 'easeInOutQuad' } : false,
      })
    }
  })
}

const clampWidth = (value: number) => {
  return Math.max(MIN_SPLIT_WIDTH_VW, Math.min(MAX_SPLIT_WIDTH_VW, value))
}

const onDragResize = (event: MouseEvent) => {
  if (!isResizing.value || props.mode !== 'split') return
  const vw = ((window.innerWidth - event.clientX) / window.innerWidth) * 100
  emit('resize-split', clampWidth(vw))
}

const stopResize = () => {
  if (!isResizing.value) return
  isResizing.value = false
  document.body.style.cursor = ''
  document.body.style.userSelect = ''
  window.removeEventListener('mousemove', onDragResize)
  window.removeEventListener('mouseup', stopResize)
}

const startResize = (event: MouseEvent) => {
  if (props.mode !== 'split') return
  event.preventDefault()
  isResizing.value = true
  document.body.style.cursor = 'col-resize'
  document.body.style.userSelect = 'none'
  window.addEventListener('mousemove', onDragResize)
  window.addEventListener('mouseup', stopResize)
}

const goPrev = () => {
  if (props.currentStepIndex <= 0) return
  autoFollow.value = false
  emit('update:currentStepIndex', props.currentStepIndex - 1)
}

const goNext = () => {
  if (props.currentStepIndex >= props.steps.length - 1) return
  autoFollow.value = false
  emit('update:currentStepIndex', props.currentStepIndex + 1)
}

watch(
  () => props.steps.length,
  (newLen, oldLen) => {
    if (newLen > oldLen && autoFollow.value) {
      emit('update:currentStepIndex', newLen - 1)
    }
  }
)

watch(
  () => [props.currentStepIndex, props.steps],
  () => {
    void updateGraph()
  },
  { deep: true }
)

watch(
  () => [props.mode, props.splitWidthVw],
  () => {
    requestAnimationFrame(() => {
      if (!network) return
      network.redraw()
      if (autoFollow.value && props.steps.length > 0) {
        fitGraphView(true)
      }
    })
  }
)

onMounted(() => {
  debugLog('mounted', {
    debugEnabled: isApgDebugEnabled(),
    hint: 'Enable by VITE_APG_DEBUG_GRAPH=true or localStorage.APG_GRAPH_DEBUG=1',
    metrics: getContainerMetrics(),
    mode: props.mode,
  })
  void updateGraph()
})

onBeforeUnmount(() => {
  debugLog('beforeUnmount')
  stopResize()
  clearLayoutFallbackTimer()
  if (network) {
    network.destroy()
    network = null
  }
})
</script>

<style scoped>
.apg-graph-panel {
  position: fixed;
  top: 0;
  right: 0;
  bottom: 0;
  z-index: 1200;
  background: var(--bg-elev);
  border-left: 1px solid var(--border);
  box-shadow: -16px 0 32px rgba(15, 23, 42, 0.1);
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

.apg-graph-panel.is-split {
  width: 50vw;
}

.apg-graph-panel.is-fullscreen {
  width: 100vw;
}

.panel-resize-handle {
  position: absolute;
  top: 0;
  left: -4px;
  width: 8px;
  height: 100%;
  cursor: col-resize;
  z-index: 1250;
}

.panel-resize-handle:hover::after,
.panel-resize-handle:active::after {
  content: '';
  position: absolute;
  top: 0;
  bottom: 0;
  left: 3px;
  width: 2px;
  background: rgba(28, 179, 155, 0.5);
}

.panel-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  padding: 14px 16px 10px;
  border-bottom: 1px solid var(--border);
}

.panel-title-group h3 {
  margin: 0;
  font-size: 15px;
  color: var(--text);
}

.panel-subtitle {
  margin-top: 3px;
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--text-muted);
}

.running-dot {
  display: inline-block;
  border-radius: 999px;
  padding: 1px 8px;
  color: #0f9f8a;
  border: 1px solid rgba(15, 159, 138, 0.3);
  background: rgba(28, 179, 155, 0.12);
}

.panel-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.panel-btn {
  border: 1px solid var(--border);
  background: var(--bg-soft);
  color: var(--text);
  border-radius: 8px;
  padding: 5px 10px;
  font-size: 12px;
  cursor: pointer;
}

.panel-btn:hover {
  background: rgba(15, 23, 42, 0.06);
}

.panel-toolbar {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 16px;
  border-bottom: 1px solid var(--border);
}

.nav-btn {
  border: 1px solid var(--border);
  background: #fff;
  color: var(--text);
  border-radius: 8px;
  padding: 5px 10px;
  font-size: 12px;
  cursor: pointer;
}

.nav-btn:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.follow-toggle {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 12px;
  color: var(--text-muted);
}

.iter-plan-card {
  border-bottom: 1px solid var(--border);
  padding: 10px 16px;
  background: rgba(15, 23, 42, 0.02);
  max-height: 34vh;
  overflow: auto;
}

.iter-plan-header {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}

.iter-badge,
.action-badge {
  display: inline-flex;
  align-items: center;
  border-radius: 999px;
  font-size: 12px;
  line-height: 1;
  padding: 4px 10px;
}

.iter-badge {
  background: rgba(15, 23, 42, 0.06);
  color: var(--text);
}

.action-badge {
  background: rgba(28, 179, 155, 0.14);
  color: #0f9f8a;
}

.iter-plan-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.iter-plan-item {
  display: flex;
  gap: 8px;
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 8px 10px;
  background: #ffffff;
}

.item-index {
  width: 20px;
  min-width: 20px;
  text-align: center;
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.08);
  color: var(--text);
  font-size: 12px;
  line-height: 20px;
}

.item-main {
  min-width: 0;
}

.item-instruction {
  color: var(--text);
  font-size: 13px;
  line-height: 1.45;
  word-break: break-word;
}

.item-meta {
  margin-top: 4px;
  color: var(--text-muted);
  font-size: 12px;
  word-break: break-word;
}

.iter-plan-empty {
  color: var(--text-muted);
  font-size: 12px;
}

.iter-plan-raw {
  margin-top: 8px;
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.04);
  border: 1px dashed var(--border);
  padding: 8px 10px;
  color: var(--text);
  font-size: 12px;
  line-height: 1.45;
  white-space: pre-wrap;
  word-break: break-word;
}

.graph-wrapper {
  position: relative;
  flex: 1;
  min-height: 0;
  overflow: hidden;
}

.graph-container {
  width: 100%;
  height: 100%;
  min-height: 0;
}

.empty-state {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
  color: var(--text-muted);
}

@media (max-width: 1100px) {
  .apg-graph-panel.is-split {
    width: 100vw;
  }

  .panel-resize-handle {
    display: none;
  }
}
</style>
