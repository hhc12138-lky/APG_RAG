import threading
import logging
from flask import Flask, render_template_string, jsonify


# 默认 5000 端口
class GraphVisualizer:
    """
    图可视化工具类，使用单例模式
    在网页浏览器端实时展示图结构和节点内容
    """
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, host='localhost', port=5000):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(GraphVisualizer, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, host='localhost', port=5000):
        if self._initialized:
            return
        
        self.host = host
        self.port = port
        self.current_graph_data = None
        self.data_version = 0  # 数据版本号，用于检测数据是否更新
        self.app = Flask(__name__)

        # 静默 Flask / Werkzeug 的 HTTP 访问日志，避免刷屏
        log = logging.getLogger("werkzeug")
        log.setLevel(logging.WARNING)
        self.app.logger.disabled = True
        
        # 设置路由
        self.app.add_url_rule('/', 'index', self._index)
        self.app.add_url_rule('/api/graph', 'get_graph', self._get_graph, methods=['GET'])
        
        # 启动 Flask 服务器（在后台线程中）
        self.server_thread = None
        self._initialized = True
        
    def start(self):
        """启动 Web 服务器"""
        if self.server_thread is None or not self.server_thread.is_alive():
            self.server_thread = threading.Thread(
                target=self._run_server,
                daemon=True
            )
            self.server_thread.start()
            print(f"Graph visualizer started at http://{self.host}:{self.port}")
    
    def _run_server(self):
        """在后台线程中运行 Flask 服务器"""
        self.app.run(host=self.host, port=self.port, debug=False, use_reloader=False)
    
    def update(self, graph):
        """
        更新图数据
        
        Args:
            graph: Graph 对象
        """
        # 如果服务器未启动，自动启动
        self.start()
        self.current_graph_data = self._graph_to_dict(graph)
        self.data_version += 1  # 增加版本号，表示数据已更新
        # print(f"Graph updated. View at http://{self.host}:{self.port}")
    
    def _graph_to_dict(self, graph):
        """
        将 Graph 对象转换为可视化专用的字典格式
        
        Args:
            graph: Graph 对象
            
        Returns:
            dict: 包含节点和边的字典
        """
        # 创建节点字典，动态获取节点属性
        nodes = []
        node_id_map = {}  # 用于映射节点对象到ID
        
        for idx, node in enumerate(graph.nodes):
            node_id = f"n{idx}"
            node_id_map[id(node)] = node_id
            
            # 获取节点完整信息
            node_type = getattr(node, 'node_type', 'Unknown')
            node_id_attr = getattr(node, 'node_id', None) or getattr(node, 'id', '-')
            instruction_full = getattr(node, 'instruction', '') or ''
            result_full = getattr(node, 'result', '') or ''
            status_full = getattr(node, 'status', None)  # 获取 status 字段
            
            # 生成截断的标签（默认显示）
            label_truncated = self._format_node_label(node, truncated=True)
            # 生成完整的标签（展开时显示）
            label_full = self._format_node_label(node, truncated=False)
            
            # 设置节点颜色：检索节点使用淡绿色背景
            node_color = {
                'background': '#E8F5E9',  # 淡绿色
                'border': '#4CAF50',
                'highlight': {
                    'background': '#C8E6C9',
                    'border': '#4CAF50'
                }
            } if node_type == 'Retrieval' else {
                'background': '#FFFFFF',  # 白色
                'border': '#2B7CE9',
                'highlight': {
                    'background': '#D2E5FF',
                    'border': '#2B7CE9'
                }
            }
            
            node_dict = {
                'id': node_id,
                'label': label_truncated,  # 默认显示截断版本
                'labelFull': label_full,    # 完整版本用于展开
                'shape': 'box',  # 使用矩形
                'widthConstraint': {'maximum': 450},  # 限制最大宽度
                'heightConstraint': {'maximum': 200},  # 限制最大高度
                'color': node_color,
                'node_type': node_type,
                'instruction': instruction_full,  # 完整内容
                'result': result_full,  # 完整内容
                'status': status_full,  # status 字段
                'node_id': node_id_attr,
                'expanded': False,  # 是否展开
                'parent_ids': getattr(node, 'parent_ids', []) or [],
            }
            
            nodes.append(node_dict)
        
        # 创建边列表
        edges = []
        for edge_from, edge_to in graph.edges:
            from_id = node_id_map.get(id(edge_from))
            to_id = node_id_map.get(id(edge_to))
            if from_id and to_id:
                edges.append({
                    'from': from_id,
                    'to': to_id,
                    'arrows': 'to'
                })
        
        return {
            'nodes': nodes,
            'edges': edges
        }
    
    def _format_node_label(self, node, truncated=True):
        """
        格式化节点标签，用于显示
        
        Args:
            node: Node 对象
            truncated: 是否截断长文本，默认True
            
        Returns:
            str: 格式化后的标签
        """
        # 获取节点基础信息
        node_id = getattr(node, 'node_id', None) or getattr(node, 'id', '-')
        node_type = getattr(node, 'node_type', 'Unknown')
        instruction = getattr(node, 'instruction', '') or ''
        result = getattr(node, 'result', '') or ''
        status = getattr(node, 'status', None)  # 获取 status 字段
        
        # 如果内容太长，截断并添加省略号
        if truncated:
            # 只显示前3个单词
            def get_first_words(text, num_words=3):
                if not text or not isinstance(text, str):
                    return ''
                words = text.strip().split()[:num_words]
                return ' '.join(words) + ('...' if len(text.strip().split()) > num_words else '')
            
            instruction = get_first_words(instruction, 3)
            result = get_first_words(result, 3)
        
        # 使用"伪富文本"多行标签，属性名单独成行，方便左对齐展示
        if truncated:
            # 简化版本：只显示 ID 和 Type，instruction 和 result 只显示前3个单词
            label_parts = [
                f"<b>ID</b>: {node_id}",
                f"<b>Type</b>: {node_type}"
            ]
            # 对于 Question 节点，显示 status
            if node_type == 'Question' and status:
                label_parts.append(f"<b>Status</b>: {status}")
            label_parts.extend([
                f"<b>Instruction</b>: {instruction}",
                f"<b>Result</b>: {result}"
            ])
            label = "\n".join(label_parts)
        else:
            # 完整版本：显示所有内容
            label_parts = [
                f"<b>ID</b>: {node_id}",
                f"<b>Type</b>: {node_type}"
            ]
            # 对于 Question 节点，显示 status
            if node_type == 'Question' and status:
                label_parts.append(f"<b>Status</b>: {status}")
            label_parts.extend([
                f"<b>Instruction</b>: {instruction}",
                f"<b>Result</b>: {result}"
            ])
            label = "\n".join(label_parts)
        return label
    
    def _index(self):
        """返回主页面 HTML"""
        html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Graph Visualizer</title>
    <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }
        #graph-container {
            width: 100%;
            height: 90vh;
            border: 1px solid #ddd;
            background-color: white;
            border-radius: 5px;
        }
        .header {
            margin-bottom: 10px;
        }
        h1 {
            font-size: 18px;
            margin: 0 0 5px 0;
            font-weight: normal;
        }
        .info {
            color: #666;
            font-size: 14px;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>Graph Visualizer</h1>
        <p class="info">Double-click nodes to expand/collapse. Last update: <span id="last-update">-</span></p>
    </div>
    <div id="graph-container"></div>
    
    <script type="text/javascript">
        let network = null;
        let nodes = null;
        let edges = null;
        let nodeExpandedState = {};  // 记录节点的展开状态
        let currentDataVersion = -1;  // 当前数据版本号
        let viewState = null;  // 保存视图状态（缩放、位置）
        
        function loadGraph(forceUpdate = false) {
            fetch('/api/graph')
                .then(response => response.json())
                .then(data => {
                    // 检查版本号，只有数据真正更新或强制刷新时才更新
                    if (!forceUpdate && data.version !== undefined && data.version === currentDataVersion) {
                        return;  // 数据未更新，不刷新
                    }
                    
                    // 保存当前视图状态（缩放和位置）
                    if (network !== null) {
                        try {
                            const scale = network.getScale();
                            const position = network.getViewPosition ? network.getViewPosition() : null;
                            viewState = {
                                scale: scale,
                                position: position
                            };
                        } catch (e) {
                            // 如果API不存在，只保存缩放
                            viewState = {
                                scale: network.getScale(),
                                position: null
                            };
                        }
                    }
                    
                    // 更新版本号
                    if (data.version !== undefined) {
                        currentDataVersion = data.version;
                    }
                    
                    if (data.nodes && data.edges) {
                        // 计算自定义布局：检索节点放在父节点左侧或右侧，纵向排布
                        function calculateCustomLayout(nodesData, edgesData) {
                            const nodePositions = {};
                            const questionNodes = nodesData.filter(n => n.node_type === 'Question');
                            const retrievalNodes = nodesData.filter(n => n.node_type === 'Retrieval');
                            
                            // 构建父子关系映射
                            const parentToRetrievals = {};
                            retrievalNodes.forEach(retNode => {
                                const parentId = retNode.parent_ids && retNode.parent_ids[0];
                                if (parentId) {
                                    if (!parentToRetrievals[parentId]) {
                                        parentToRetrievals[parentId] = [];
                                    }
                                    parentToRetrievals[parentId].push(retNode.id);
                                }
                            });
                            
                            // 先布局问题节点：从上到下，水平居中
                            const startX = 400;
                            let currentY = 100;
                            const questionSpacing = 250;
                            
                            questionNodes.forEach((qNode, idx) => {
                                nodePositions[qNode.id] = {
                                    x: startX,
                                    y: currentY + idx * questionSpacing
                                };
                            });
                            
                            // 布局检索节点：尽量放在左右界面两边，左右两侧节点数量尽量平衡
                            retrievalNodes.forEach((retNode, idx) => {
                                const parentId = retNode.parent_ids && retNode.parent_ids[0];
                                if (parentId && nodePositions[parentId]) {
                                    const parentPos = nodePositions[parentId];
                                    const siblings = parentToRetrievals[parentId] || [];
                                    const siblingIndex = siblings.indexOf(retNode.id);
                                    
                                    // 平衡分配：前一半放左侧，后一半放右侧，尽量靠边
                                    const totalSiblings = siblings.length;
                                    const midPoint = Math.ceil(totalSiblings / 2);
                                    const isLeftSide = siblingIndex < midPoint;
                                    const side = isLeftSide ? -1 : 1; // -1 左侧，1 右侧
                                    const offsetX = side * 500; // 增加左右偏移距离，让节点更靠边
                                    
                                    // 纵向排布：左侧和右侧分别从上到下排列
                                    let offsetY;
                                    if (isLeftSide) {
                                        // 左侧：从第一个开始向下排列
                                        const leftCount = midPoint;
                                        offsetY = (siblingIndex - (leftCount - 1) / 2) * 130;
                                    } else {
                                        // 右侧：从中间位置开始向下排列
                                        const rightStartIndex = midPoint;
                                        const rightCount = totalSiblings - rightStartIndex;
                                        offsetY = (siblingIndex - rightStartIndex - (rightCount - 1) / 2) * 130;
                                    }
                                    
                                    nodePositions[retNode.id] = {
                                        x: parentPos.x + offsetX,
                                        y: parentPos.y + offsetY
                                    };
                                } else {
                                    // 如果没有父节点，放在默认位置
                                    nodePositions[retNode.id] = {
                                        x: 100 + (idx % 3) * 200,
                                        y: 100 + Math.floor(idx / 3) * 150
                                    };
                                }
                            });
                            
                            return nodePositions;
                        }
                        
                        // 完全替换：计算所有节点的初始布局位置
                        const initialPositions = calculateCustomLayout(data.nodes, data.edges);
                        
                        // 处理节点数据，完全重新创建（不保留旧状态，避免残留）
                        const processedNodes = data.nodes.map(node => {
                            const nodeId = node.id;
                            
                            const newNode = {
                                ...node,
                                expanded: false,  // 完全更新，重置展开状态
                                label: node.label,  // 使用默认截断标签
                                heightConstraint: { maximum: 200 },
                                widthConstraint: { maximum: 450 }
                            };
                            
                            // 使用计算的位置
                            if (initialPositions[nodeId]) {
                                newNode.x = initialPositions[nodeId].x;
                                newNode.y = initialPositions[nodeId].y;
                            }
                            
                            // 允许拖动
                            newNode.fixed = { x: false, y: false };
                            
                            return newNode;
                        });
                        
                        // 完全替换节点数据集（清除所有旧节点，避免残留）
                        if (nodes === null) {
                            nodes = new vis.DataSet(processedNodes);
                        } else {
                            nodes.clear();  // 清除所有旧节点
                            nodes.add(processedNodes);  // 添加所有新节点
                        }
                        
                        // 完全替换边数据集（清除所有旧边，避免残留）
                        if (edges === null) {
                            edges = new vis.DataSet(data.edges);
                        } else {
                            edges.clear();  // 清除所有旧边
                            edges.add(data.edges);  // 添加所有新边
                        }
                        
                        // 清除展开状态记录（因为是完全更新）
                        nodeExpandedState = {};
                        
                        // 创建网络图
                        const container = document.getElementById('graph-container');
                        const data_vis = {
                            nodes: nodes,
                            edges: edges
                        };
                        
                        const options = {
                            nodes: {
                                shape: 'box',
                                font: {
                                    size: 14,
                                    multi: 'html',
                                    align: 'left'
                                },
                                margin: 10,
                                borderWidth: 2,
                                shadow: true
                            },
                            edges: {
                                arrows: {
                                    to: {
                                        enabled: true,
                                        scaleFactor: 1.2
                                    }
                                },
                                smooth: {
                                    type: 'continuous',
                                    roundness: 0.5
                                },
                                color: {
                                    color: '#848484',
                                    highlight: '#848484'
                                }
                            },
                            layout: {
                                improvedLayout: false  // 不使用自动布局，使用手动计算的位置
                            },
                            physics: {
                                enabled: false  // 直接禁用物理引擎，避免节点反弹，允许手动拖动和节点重叠
                            },
                            interaction: {
                                hover: true,
                                tooltipDelay: 200,
                                zoomView: true,
                                dragView: true,
                                dragNodes: true  // 允许拖动节点
                            }
                        };
                        
                        if (network === null) {
                            // 首次创建网络图
                            network = new vis.Network(container, data_vis, options);
                            
                            // 添加双击事件监听器
                            network.on("doubleClick", function(params) {
                                if (params.nodes.length > 0) {
                                    const nodeId = params.nodes[0];
                                    const node = nodes.get(nodeId);
                                    if (node) {
                                        // 获取节点当前实际位置（考虑用户可能的拖动）
                                        const currentPositions = network.getPositions([nodeId]);
                                        const currentPos = currentPositions[nodeId];
                                        
                                        // 切换展开状态
                                        const isExpanded = nodeExpandedState[nodeId] || false;
                                        nodeExpandedState[nodeId] = !isExpanded;
                                        
                                        // 如果没有 labelFull，从原始数据生成
                                        let fullLabel = node.labelFull;
                                        if (!fullLabel && node.instruction !== undefined && node.result !== undefined) {
                                            const nodeIdAttr = node.node_id || nodeId;
                                            const nodeType = node.node_type || 'Unknown';
                                            const instruction = node.instruction || '';
                                            const result = node.result || '';
                                            const status = node.status || null;
                                            
                                            // 构建标签部分
                                            let labelParts = [
                                                `<b>ID</b>: ${nodeIdAttr}`,
                                                `<b>Type</b>: ${nodeType}`
                                            ];
                                            // 对于 Question 节点，添加 status
                                            if (nodeType === 'Question' && status) {
                                                labelParts.push(`<b>Status</b>: ${status}`);
                                            }
                                            labelParts.push(
                                                `<b>Instruction</b>: ${instruction}`,
                                                `<b>Result</b>: ${result}`
                                            );
                                            fullLabel = labelParts.join('\\n');
                                        }
                                        
                                        // 更新节点标签和大小约束，保留当前位置
                                        const updatedNode = {
                                            id: nodeId,
                                            label: !isExpanded ? (fullLabel || node.label) : node.label,
                                            heightConstraint: !isExpanded ? { maximum: 600 } : { maximum: 200 },
                                            widthConstraint: !isExpanded ? { maximum: 800 } : { maximum: 450 },
                                            expanded: !isExpanded,
                                            // 保留当前位置，确保节点不会移动
                                            x: currentPos ? currentPos.x : (node.x !== undefined ? node.x : undefined),
                                            y: currentPos ? currentPos.y : (node.y !== undefined ? node.y : undefined),
                                            fixed: { x: false, y: false }  // 允许拖动，但保持当前位置
                                        };
                                        
                                        nodes.update(updatedNode);
                                        
                                        // 如果获取到了当前位置，再次确认设置位置（防止位置丢失）
                                        if (currentPos) {
                                            setTimeout(function() {
                                                network.moveNode(nodeId, currentPos.x, currentPos.y);
                                            }, 10);
                                        }
                                    }
                                }
                            });
                        } else {
                            // 更新网络数据
                            network.setData(data_vis);
                        }
                        
                        // 恢复视图状态（缩放和位置）
                        if (viewState !== null && network !== null && viewState.scale !== undefined) {
                            setTimeout(() => {
                                try {
                                    if (viewState.position) {
                                        network.moveTo({
                                            position: viewState.position,
                                            scale: viewState.scale,
                                            animation: false  // 不带动画，立即恢复
                                        });
                                    } else {
                                        // 只恢复缩放
                                        network.moveTo({
                                            scale: viewState.scale,
                                            animation: false
                                        });
                                    }
                                } catch (e) {
                                    console.log('Could not restore view state:', e);
                                }
                            }, 100);
                        }
                        
                        // 更新最后更新时间
                        document.getElementById('last-update').textContent = new Date().toLocaleTimeString();
                    }
                })
                .catch(error => {
                    console.error('Error loading graph:', error);
                });
        }
        
        // 初始加载
        loadGraph();
        
        // 轻量级轮询：仅检测数据版本变化，不会重置视图状态
        // 每1.5秒检查一次，如果数据版本未变化则不更新视图
        setInterval(() => loadGraph(false), 1500);
    </script>
</body>
</html>
        """
        return render_template_string(html_template)
    
    def _get_graph(self):
        """返回当前图数据的 JSON"""
        if self.current_graph_data is None:
            return jsonify({'nodes': [], 'edges': [], 'version': self.data_version})
        result = dict(self.current_graph_data)
        result['version'] = self.data_version
        return jsonify(result)


# 单例实例获取函数
def get_visualizer(host='localhost', port=5000):
    """
    获取图可视化器单例实例
    
    Args:
        host: 服务器主机地址，默认为 'localhost'
        port: 服务器端口，默认为 5000
        
    Returns:
        GraphVisualizer: 图可视化器实例
    """
    visualizer = GraphVisualizer(host=host, port=port)
    visualizer.start()
    return visualizer





if __name__ == "__main__":
    from apg_ppl.src.module.graph import Graph, Node
    # 创建图
    graph = Graph()
    node1 = Node("Question", instruction="What is AI?")
    node2 = Node("Answer", instruction="Provide definition", result="AI stands for Artificial Intelligence.")
    graph.add_node(node1)
    graph.add_node(node2)
    graph.add_edge(node1, node2)

    # 使用可视化工具（单例模式）
    # __init__ 只初始化 Flask app 和路由，不启动服务器
    # 服务器在首次调用 update() 时通过 self.start() 启动
    visualizer = GraphVisualizer()
    visualizer.update(graph)  # 自动启动服务器并更新图

    # 或者使用便捷函数
    visualizer = get_visualizer()
    visualizer.update(graph)