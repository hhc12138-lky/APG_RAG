import threading
import logging
from flask import Flask, render_template_string, jsonify


# 默认 5000 端口
class GraphEvolutionVisualizer:
    """
    图演变可视化工具类，使用单例模式
    在网页浏览器端实时展示 plan 演变过程，支持前后轮次切换
    新增的节点和边使用橙色高亮显示
    """
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, host='localhost', port=5001):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(GraphEvolutionVisualizer, cls).__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, host='localhost', port=5001):
        if self._initialized:
            return
        
        self.host = host
        self.port = port
        self.recorder_list = None
        self.current_iter_index = 0  # 当前显示的轮次索引（0-based）
        self.data_version = 0
        
        self.app = Flask(__name__)

        # 静默 Flask / Werkzeug 的 HTTP 访问日志，避免刷屏
        log = logging.getLogger("werkzeug")
        log.setLevel(logging.WARNING)
        self.app.logger.disabled = True
        
        # 设置路由
        self.app.add_url_rule('/', 'index', self._index)
        self.app.add_url_rule('/api/graph', 'get_graph', self._get_graph, methods=['GET'])
        self.app.add_url_rule('/api/navigate', 'navigate', self._navigate, methods=['POST'])
        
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
            print(f"Graph evolution visualizer started at http://{self.host}:{self.port}")
    
    def _run_server(self):
        """在后台线程中运行 Flask 服务器"""
        self.app.run(host=self.host, port=self.port, debug=False, use_reloader=False)
    
    def update(self, recorder_list):
        """
        更新 recorder 列表数据
        
        Args:
            recorder_list: recorder 列表，每个元素包含 iter_num, plan_input, plan_output
        """
        # 如果服务器未启动，自动启动
        self.start()
        self.recorder_list = recorder_list
        self.current_iter_index = 0  # 重置到第一个轮次
        self.data_version += 1
    
    def _get_current_graph_data(self):
        """
        获取当前轮次的图数据，并计算新增的节点和边
        
        Returns:
            dict: 包含节点和边的字典，以及新增节点和边的标识
        """
        if not self.recorder_list or self.current_iter_index < 0 or self.current_iter_index >= len(self.recorder_list):
            return {'nodes': [], 'edges': [], 'new_node_ids': set(), 'new_edge_keys': set(), 'iter_num': 0, 'total_iters': 0}
        
        current_record = self.recorder_list[self.current_iter_index]
        graph_json = current_record.get('plan_input', {}).get('graph', {})
        
        # 获取当前轮次的节点和边
        current_nodes = graph_json.get('nodes', [])
        current_edges = graph_json.get('edges', [])
        
        # 计算新增的节点和边
        new_node_ids = set()
        new_edge_keys = set()
        
        if self.current_iter_index > 0:
            # 获取上一轮次的图数据
            prev_record = self.recorder_list[self.current_iter_index - 1]
            prev_graph_json = prev_record.get('plan_input', {}).get('graph', {})
            prev_nodes = prev_graph_json.get('nodes', [])
            prev_edges = prev_graph_json.get('edges', [])
            
            # 上一轮次存在的节点 ID
            prev_node_ids = {node.get('node_id') for node in prev_nodes if node.get('node_id')}
            # 当前轮次的节点 ID
            current_node_ids = {node.get('node_id') for node in current_nodes if node.get('node_id')}
            # 新增的节点 ID
            new_node_ids = current_node_ids - prev_node_ids
            
            # 上一轮次存在的边（使用 (from, to) 作为 key）
            prev_edge_keys = {
                (edge.get('from'), edge.get('to'))
                for edge in prev_edges
                if edge.get('from') and edge.get('to')
            }
            # 当前轮次的边
            current_edge_keys = {
                (edge.get('from'), edge.get('to'))
                for edge in current_edges
                if edge.get('from') and edge.get('to')
            }
            # 新增的边
            new_edge_keys = current_edge_keys - prev_edge_keys
        else:
            # 第一轮次，所有节点和边都是新增的
            new_node_ids = {node.get('node_id') for node in current_nodes if node.get('node_id')}
            new_edge_keys = {
                (edge.get('from'), edge.get('to'))
                for edge in current_edges
                if edge.get('from') and edge.get('to')
            }
        
        # 转换为可视化格式
        nodes_data, edges_data = self._graph_json_to_visualization_format(
            current_nodes, current_edges, new_node_ids, new_edge_keys
        )
        
        return {
            'nodes': nodes_data,
            'edges': edges_data,
            'new_node_ids': list(new_node_ids),
            'new_edge_keys': [list(key) for key in new_edge_keys],
            'iter_num': current_record.get('iter_num', self.current_iter_index + 1),
            'total_iters': len(self.recorder_list),
            'current_index': self.current_iter_index
        }
    
    def _graph_json_to_visualization_format(self, nodes_json, edges_json, new_node_ids, new_edge_keys):
        """
        将图 JSON 数据转换为可视化格式，并标记新增的节点和边
        
        Args:
            nodes_json: 节点 JSON 列表
            edges_json: 边 JSON 列表
            new_node_ids: 新增节点 ID 集合
            new_edge_keys: 新增边 (from, to) 键集合
            
        Returns:
            tuple: (nodes_data, edges_data)
        """
        nodes = []
        node_id_map = {}  # node_id -> 可视化 ID
        
        for idx, node_json in enumerate(nodes_json):
            node_id_vis = f"n{idx}"
            node_id = node_json.get('node_id')
            if node_id:
                node_id_map[node_id] = node_id_vis
            
            node_type = node_json.get('node_type', 'Unknown')
            instruction = node_json.get('instruction', '') or ''
            result = node_json.get('result', '') or ''
            status = node_json.get('status', None)
            
            # 判断是否为新增节点
            is_new = node_id in new_node_ids
            
            # 生成标签
            label_truncated = self._format_node_label(node_json, truncated=True)
            label_full = self._format_node_label(node_json, truncated=False)
            
            # 设置节点颜色：新增节点使用橙色边框，检索节点使用淡绿色背景
            if is_new:
                # 新增节点：橙色边框
                node_color = {
                    'background': '#FFF3E0' if node_type != 'Retrieval' else '#E8F5E9',  # 橙色背景或淡绿色
                    'border': '#FF9800',  # 橙色边框
                    'highlight': {
                        'background': '#FFE0B2',
                        'border': '#FF9800'
                    }
                }
            elif node_type == 'Retrieval':
                # 检索节点：淡绿色背景
                node_color = {
                    'background': '#E8F5E9',
                    'border': '#4CAF50',
                    'highlight': {
                        'background': '#C8E6C9',
                        'border': '#4CAF50'
                    }
                }
            else:
                # 普通节点：白色背景
                node_color = {
                    'background': '#FFFFFF',
                    'border': '#2B7CE9',
                    'highlight': {
                        'background': '#D2E5FF',
                        'border': '#2B7CE9'
                    }
                }
            
            node_dict = {
                'id': node_id_vis,
                'label': label_truncated,
                'labelFull': label_full,
                'shape': 'box',
                'widthConstraint': {'maximum': 450},
                'heightConstraint': {'maximum': 200},
                'color': node_color,
                'node_type': node_type,
                'instruction': instruction,
                'result': result,
                'status': status,
                'node_id': node_id,
                'expanded': False,
                'parent_ids': node_json.get('parent_ids', []) or [],
                'is_new': is_new
            }
            
            nodes.append(node_dict)
        
        # 创建边列表
        edges = []
        for edge_json in edges_json:
            from_id = edge_json.get('from')
            to_id = edge_json.get('to')
            from_vis = node_id_map.get(from_id)
            to_vis = node_id_map.get(to_id)
            
            if from_vis and to_vis:
                # 判断是否为新增边
                is_new = (from_id, to_id) in new_edge_keys
                
                edge_dict = {
                    'from': from_vis,
                    'to': to_vis,
                    'arrows': 'to',
                    'color': {
                        'color': '#FF9800' if is_new else '#848484',  # 新增边为橙色，否则灰色
                        'highlight': '#FF9800' if is_new else '#848484'
                    },
                    'width': 3 if is_new else 2,  # 新增边更粗
                    'is_new': is_new
                }
                edges.append(edge_dict)
        
        return nodes, edges
    
    def _format_node_label(self, node_json, truncated=True):
        """
        格式化节点标签，用于显示
        
        Args:
            node_json: 节点 JSON 字典
            truncated: 是否截断长文本，默认True
            
        Returns:
            str: 格式化后的标签
        """
        node_id = node_json.get('node_id', '-')
        node_type = node_json.get('node_type', 'Unknown')
        instruction = node_json.get('instruction', '') or ''
        result = node_json.get('result', '') or ''
        status = node_json.get('status', None)
        
        if truncated:
            def get_first_words(text, num_words=3):
                if not text or not isinstance(text, str):
                    return ''
                words = text.strip().split()[:num_words]
                return ' '.join(words) + ('...' if len(text.strip().split()) > num_words else '')
            
            instruction = get_first_words(instruction, 3)
            result = get_first_words(result, 3)
        
        label_parts = [
            f"<b>ID</b>: {node_id}",
            f"<b>Type</b>: {node_type}"
        ]
        
        if node_type == 'Question' and status:
            label_parts.append(f"<b>Status</b>: {status}")
        
        label_parts.extend([
            f"<b>Instruction</b>: {instruction}",
            f"<b>Result</b>: {result}"
        ])
        
        return "\n".join(label_parts)
    
    def _index(self):
        """返回主页面 HTML"""
        html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Graph Evolution Visualizer</title>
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
            height: 85vh;
            border: 1px solid #ddd;
            background-color: white;
            border-radius: 5px;
        }
        .header {
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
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
        .controls {
            display: flex;
            gap: 10px;
            align-items: center;
        }
        button {
            padding: 8px 16px;
            font-size: 14px;
            cursor: pointer;
            border: 1px solid #ddd;
            border-radius: 4px;
            background-color: white;
        }
        button:hover:not(:disabled) {
            background-color: #f0f0f0;
        }
        button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        .iter-info {
            font-weight: bold;
            color: #333;
            margin: 0 10px;
        }
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1>Graph Evolution Visualizer</h1>
            <p class="info">Double-click nodes to expand/collapse. Orange indicates new nodes/edges in current iteration.</p>
            <p class="info">Last update: <span id="last-update">-</span></p>
        </div>
        <div class="controls">
            <button id="prev-btn" onclick="navigate(-1)">← Previous</button>
            <span class="iter-info" id="iter-info">Iteration 0/0</span>
            <button id="next-btn" onclick="navigate(1)">Next →</button>
        </div>
    </div>
    <div id="graph-container"></div>
    
    <script type="text/javascript">
        let network = null;
        let nodes = null;
        let edges = null;
        let nodeExpandedState = {};
        let currentDataVersion = -1;
        let viewState = null;
        let totalIters = 0;
        let currentIndex = 0;
        
        function loadGraph(forceUpdate = false) {
            fetch('/api/graph')
                .then(response => response.json())
                .then(data => {
                    if (!forceUpdate && data.version !== undefined && data.version === currentDataVersion) {
                        return;
                    }
                    
                    // 保存视图状态
                    if (network !== null) {
                        try {
                            const scale = network.getScale();
                            const position = network.getViewPosition ? network.getViewPosition() : null;
                            viewState = { scale: scale, position: position };
                        } catch (e) {
                            viewState = { scale: network.getScale(), position: null };
                        }
                    }
                    
                    if (data.version !== undefined) {
                        currentDataVersion = data.version;
                    }
                    
                    // 更新迭代信息
                    totalIters = data.total_iters || 0;
                    currentIndex = data.current_index !== undefined ? data.current_index : 0;
                    updateNavigationUI();
                    
                    if (data.nodes && data.edges) {
                        // 计算自定义布局
                        const initialPositions = calculateCustomLayout(data.nodes, data.edges);
                        
                        // 处理节点数据
                        const processedNodes = data.nodes.map(node => {
                            const newNode = {
                                ...node,
                                expanded: false,
                                label: node.label,
                                heightConstraint: { maximum: 200 },
                                widthConstraint: { maximum: 450 }
                            };
                            
                            if (initialPositions[node.id]) {
                                newNode.x = initialPositions[node.id].x;
                                newNode.y = initialPositions[node.id].y;
                            }
                            
                            newNode.fixed = { x: false, y: false };
                            return newNode;
                        });
                        
                        // 更新节点数据集
                        if (nodes === null) {
                            nodes = new vis.DataSet(processedNodes);
                        } else {
                            nodes.clear();
                            nodes.add(processedNodes);
                        }
                        
                        // 更新边数据集
                        if (edges === null) {
                            edges = new vis.DataSet(data.edges);
                        } else {
                            edges.clear();
                            edges.add(data.edges);
                        }
                        
                        nodeExpandedState = {};
                        
                        // 创建或更新网络图
                        const container = document.getElementById('graph-container');
                        const data_vis = { nodes: nodes, edges: edges };
                        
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
                                }
                            },
                            layout: {
                                improvedLayout: false
                            },
                            physics: {
                                enabled: false
                            },
                            interaction: {
                                hover: true,
                                tooltipDelay: 200,
                                zoomView: true,
                                dragView: true,
                                dragNodes: true
                            }
                        };
                        
                        if (network === null) {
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
                                        
                                        const isExpanded = nodeExpandedState[nodeId] || false;
                                        nodeExpandedState[nodeId] = !isExpanded;
                                        
                                        let fullLabel = node.labelFull;
                                        if (!fullLabel && node.instruction !== undefined && node.result !== undefined) {
                                            const nodeIdAttr = node.node_id || nodeId;
                                            const nodeType = node.node_type || 'Unknown';
                                            const instruction = node.instruction || '';
                                            const result = node.result || '';
                                            const status = node.status || null;
                                            
                                            let labelParts = [
                                                `<b>ID</b>: ${nodeIdAttr}`,
                                                `<b>Type</b>: ${nodeType}`
                                            ];
                                            if (nodeType === 'Question' && status) {
                                                labelParts.push(`<b>Status</b>: ${status}`);
                                            }
                                            labelParts.push(
                                                `<b>Instruction</b>: ${instruction}`,
                                                `<b>Result</b>: ${result}`
                                            );
                                            fullLabel = labelParts.join('\\n');
                                        }
                                        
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
                            network.setData(data_vis);
                        }
                        
                        // 恢复视图状态
                        if (viewState !== null && network !== null && viewState.scale !== undefined) {
                            setTimeout(() => {
                                try {
                                    if (viewState.position) {
                                        network.moveTo({
                                            position: viewState.position,
                                            scale: viewState.scale,
                                            animation: false
                                        });
                                    } else {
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
                        
                        document.getElementById('last-update').textContent = new Date().toLocaleTimeString();
                    }
                })
                .catch(error => {
                    console.error('Error loading graph:', error);
                });
        }
        
        function calculateCustomLayout(nodesData, edgesData) {
            const nodePositions = {};
            const questionNodes = nodesData.filter(n => n.node_type === 'Question');
            const retrievalNodes = nodesData.filter(n => n.node_type === 'Retrieval');
            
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
            
            const startX = 400;
            let currentY = 100;
            const questionSpacing = 250;
            
            questionNodes.forEach((qNode, idx) => {
                nodePositions[qNode.id] = {
                    x: startX,
                    y: currentY + idx * questionSpacing
                };
            });
            
            retrievalNodes.forEach((retNode, idx) => {
                const parentId = retNode.parent_ids && retNode.parent_ids[0];
                if (parentId && nodePositions[parentId]) {
                    const parentPos = nodePositions[parentId];
                    const siblings = parentToRetrievals[parentId] || [];
                    const siblingIndex = siblings.indexOf(retNode.id);
                    
                    const totalSiblings = siblings.length;
                    const midPoint = Math.ceil(totalSiblings / 2);
                    const isLeftSide = siblingIndex < midPoint;
                    const side = isLeftSide ? -1 : 1;
                    const offsetX = side * 500;
                    
                    let offsetY;
                    if (isLeftSide) {
                        const leftCount = midPoint;
                        offsetY = (siblingIndex - (leftCount - 1) / 2) * 130;
                    } else {
                        const rightStartIndex = midPoint;
                        const rightCount = totalSiblings - rightStartIndex;
                        offsetY = (siblingIndex - rightStartIndex - (rightCount - 1) / 2) * 130;
                    }
                    
                    nodePositions[retNode.id] = {
                        x: parentPos.x + offsetX,
                        y: parentPos.y + offsetY
                    };
                } else {
                    nodePositions[retNode.id] = {
                        x: 100 + (idx % 3) * 200,
                        y: 100 + Math.floor(idx / 3) * 150
                    };
                }
            });
            
            return nodePositions;
        }
        
        function updateNavigationUI() {
            document.getElementById('iter-info').textContent = `Iteration ${currentIndex + 1}/${totalIters}`;
            document.getElementById('prev-btn').disabled = currentIndex <= 0;
            document.getElementById('next-btn').disabled = currentIndex >= totalIters - 1;
        }
        
        function navigate(delta) {
            fetch('/api/navigate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ delta: delta })
            })
            .then(response => response.json())
            .then(data => {
                if (data.success) {
                    loadGraph(true);
                }
            })
            .catch(error => {
                console.error('Error navigating:', error);
            });
        }
        
        // 初始加载
        loadGraph();
        
        // 轮询更新
        setInterval(() => loadGraph(false), 1500);
    </script>
</body>
</html>
        """
        return render_template_string(html_template)
    
    def _get_graph(self):
        """返回当前轮次图数据的 JSON"""
        graph_data = self._get_current_graph_data()
        graph_data['version'] = self.data_version
        return jsonify(graph_data)
    
    def _navigate(self):
        """处理前后导航请求"""
        from flask import request
        data = request.get_json()
        delta = data.get('delta', 0)
        
        if self.recorder_list:
            new_index = self.current_iter_index + delta
            if 0 <= new_index < len(self.recorder_list):
                self.current_iter_index = new_index
                self.data_version += 1
                return jsonify({'success': True, 'current_index': self.current_iter_index})
        
        return jsonify({'success': False})


# 单例实例获取函数
def get_evolution_visualizer(host='localhost', port=5001):
    """
    获取图演变可视化器单例实例
    
    Args:
        host: 服务器主机地址，默认为 'localhost'
        port: 服务器端口，默认为 5001（避免与 graph_visualize 冲突）
        
    Returns:
        GraphEvolutionVisualizer: 图演变可视化器实例
    """
    visualizer = GraphEvolutionVisualizer(host=host, port=port)
    visualizer.start()
    return visualizer


if __name__ == "__main__":
    # 测试代码
    from apg_ppl.src.module.graph import Graph, Node
    
    # 创建测试数据
    recorder_list = [
        {
            'iter_num': 1,
            'plan_input': {
                'graph': {
                    'nodes': [
                        {
                            'node_type': 'Question',
                            'instruction': 'What is AI?',
                            'result': None,
                            'node_id': 'q0',
                            'parent_ids': [],
                            'status': 'processing'
                        }
                    ],
                    'edges': []
                }
            }
        },
        {
            'iter_num': 2,
            'plan_input': {
                'graph': {
                    'nodes': [
                        {
                            'node_type': 'Question',
                            'instruction': 'What is AI?',
                            'result': None,
                            'node_id': 'q0',
                            'parent_ids': [],
                            'status': 'processing'
                        },
                        {
                            'node_type': 'Question',
                            'instruction': 'Define AI',
                            'result': None,
                            'node_id': 'q1',
                            'parent_ids': ['q0'],
                            'status': 'processing'
                        }
                    ],
                    'edges': [
                        {'from': 'q0', 'to': 'q1'}
                    ]
                }
            }
        }
    ]
    
    visualizer = get_evolution_visualizer()
    visualizer.update(recorder_list)

