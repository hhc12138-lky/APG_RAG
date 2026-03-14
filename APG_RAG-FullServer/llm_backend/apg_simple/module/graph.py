from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple
from collections import deque

if TYPE_CHECKING:
    from apg_ppl.utils.graph_visualize import GraphVisualizer


@dataclass
class Node:
    """
    新框架下的结点：
    - 仅两类：Question / Retrieval
    - 使用字符串 id，例如 q1, q2, q2_r1, q2_r2 ...
    - parent_ids 记录父问题/检索结点的 id，真实的 Node 引用由 Graph 维护
    - status: 节点状态，问题节点默认为"processing"，检索节点默认为None
    """

    node_type: str  # "Question" or "Retrieval"
    instruction: Optional[str] = None
    result: Optional[str] = None
    node_id: Optional[str] = None
    parent_ids: List[str] = field(default_factory=list)
    status: Optional[str] = (
        None  # "processing", "completed", "terminated" for Question nodes; None for Retrieval nodes
    )

    # 运行时辅助属性：孩子结点引用（不强依赖）
    edges: List["Node"] = field(default_factory=list, repr=False)

    @property
    def id(self) -> Optional[str]:
        return self.node_id

    @id.setter
    def id(self, value: str) -> None:
        self.node_id = value


class Graph:
    """
    新框架的图结构：
    - 只维护两类结点：Question / Retrieval
    - 为 Question 结点分配顺序 id：q1, q2, ...
    - 为某个 Question 结点下的检索结点分配 id：q2_r1, q2_r2, ...
    - 维护 id -> Node 的查找映射，方便在动作里直接根据结点 id 定位
    """

    def __init__(self) -> None:
        self.nodes: List[Node] = []
        self.edges: List[Tuple[Node, Node]] = []

        # id -> node
        self.id2node: Dict[str, Node] = {}

        # 问题结点编号 从1开始 q0是默认的原始问题
        self._next_question_id: int = 1
        # 每个问题结点下的检索编号计数
        self._retrieval_counters: Dict[str, int] = {}

    # ------------------------------------------------------------------ #
    # id 分配逻辑
    # ------------------------------------------------------------------ #
    def _alloc_question_id(self) -> str:
        node_id = f"q{self._next_question_id}"
        self._next_question_id += 1
        return node_id

    def _alloc_retrieval_id(self, parent_question_id: str) -> str:
        count = self._retrieval_counters.get(parent_question_id, 0) + 1
        self._retrieval_counters[parent_question_id] = count
        return f"{parent_question_id}_r{count}"

    # ------------------------------------------------------------------ #
    # 结点/边管理
    # ------------------------------------------------------------------ #
    def _register_node(self, node: Node) -> None:
        if not node.node_id:
            raise ValueError("Node must have a non-empty node_id before registration.")

        self.nodes.append(node)
        self.id2node[node.node_id] = node

        # 根据 parent_ids 自动补充边
        for pid in node.parent_ids:
            parent = self.id2node.get(pid)
            if parent is not None:
                self.add_edge(parent, node)

    def add_question_node(
        self,
        instruction: str,
        parent_ids: Optional[List[str]] = None,
        node_id: Optional[str] = None,
        visualizer: Optional["GraphVisualizer"] = None,
    ) -> Node:
        """
        新增一个问题结点。
        - 如果未显式给出 node_id，则自动分配 q{i} 编号
        - 如果提供了 visualizer，会自动更新可视化界面
        """
        qid = node_id or self._alloc_question_id()
        node = Node(
            node_type="Question",
            instruction=instruction,
            node_id=qid,
            parent_ids=list(parent_ids or []),
            status="processing",  # 问题节点默认为"处理中"
        )
        self._register_node(node)
        # 自动更新可视化界面
        if visualizer is not None:
            try:
                visualizer.update(self)
            except Exception:  # pylint: disable=broad-except
                # 可视化更新失败不影响节点添加
                pass
        return node

    def add_retrieval_node(
        self,
        instruction: str,
        parent_question_id: str,
        node_id: Optional[str] = None,
        visualizer: Optional["GraphVisualizer"] = None,
    ) -> Node:
        """
        新增一个检索结点。
        - 必须指定父问题结点 id（parent_question_id）
        - 如果未显式给出 node_id，则在该问题结点下分配 qX_rY 编号
        - 如果提供了 visualizer，会自动更新可视化界面
        """
        rid = node_id or self._alloc_retrieval_id(parent_question_id)
        node = Node(
            node_type="Retrieval",
            instruction=instruction,
            node_id=rid,
            parent_ids=[parent_question_id],
            status=None,  # 检索节点默认为None
        )
        self._register_node(node)
        # 自动更新可视化界面
        if visualizer is not None:
            try:
                visualizer.update(self)
            except Exception:  # pylint: disable=broad-except
                # 可视化更新失败不影响节点添加
                pass
        return node

    def add_edge(self, node_from: Node, node_to: Node) -> None:
        """
        显式添加一条边。
        """
        self.edges.append((node_from, node_to))
        node_from.edges.append(node_to)
        if node_to.node_id and node_from.node_id:
            # 确保子结点的 parent_ids 中包含父 id
            if node_from.node_id not in node_to.parent_ids:
                node_to.parent_ids.append(node_from.node_id)

    def get_node(self, node_id: str) -> Optional[Node]:
        return self.id2node.get(node_id)

    # ------------------------------------------------------------------ #
    # 辅助方法：遍历父/子结点
    # ------------------------------------------------------------------ #
    def get_parent_nodes(self, node: Node) -> List[Node]:
        parents: List[Node] = []
        for pid in node.parent_ids:
            parent = self.id2node.get(pid)
            if parent is not None:
                parents.append(parent)
        return parents

    def get_children(self, node: Node) -> List[Node]:
        return list(node.edges)

    def check_and_terminate_question_nodes(
        self, question_node: Optional[Node] = None, threshold: int = 5
    ) -> List[str]:
        """
        检查特定问题节点（或所有问题节点）关联的检索节点数量，如果超过阈值，将该问题节点的状态设置为终止。

        Args:
            question_node: 要检查的问题节点，如果为 None，则检查所有问题节点
            threshold: 检索节点数量阈值，默认5。如果问题节点关联的检索节点数量超过此值，则终止该节点

        Returns:
            List[str]: 被终止的问题节点 id 列表
        """
        terminated_node_ids = []

        # 确定要检查的问题节点列表
        if question_node is not None:
            if question_node.node_type != "Question":
                return terminated_node_ids  # 如果不是问题节点，直接返回
            question_nodes_to_check = [question_node]
        else:
            # 检查所有问题节点
            question_nodes_to_check = [
                node for node in self.nodes if node.node_type == "Question"
            ]

        # 对每个问题节点进行检查
        for qnode in question_nodes_to_check:
            # 获取该问题节点的所有子节点
            children = self.get_children(qnode)
            # 统计检索节点数量
            retrieval_count = sum(
                1 for child in children if child.node_type == "Retrieval"
            )

            # 如果检索节点数量超过阈值，且节点状态不是已终止，则设置为终止
            if retrieval_count > threshold:
                if qnode.status != "terminated":
                    qnode.status = "terminated"
                    terminated_node_ids.append(qnode.node_id)

        return terminated_node_ids

    # ------------------------------------------------------------------ #
    # 辅助方法：保存为json与转换
    # ------------------------------------------------------------------ #
    def to_json(self) -> Dict:
        """
        将 Graph 转换为可序列化的字典格式，方便保存为 JSON。

        返回的字典包含：
        - nodes: 所有节点的信息（不包括运行时辅助属性 edges）
        - edges: 边的列表，使用节点ID表示
        - metadata: 图的元数据（下一个问题ID、检索计数器等）
        """
        # 序列化节点（不包括运行时辅助属性 edges）
        nodes_data = []
        for node in self.nodes:
            node_dict = {
                "node_type": node.node_type,
                "instruction": node.instruction,
                "result": node.result,
                "node_id": node.node_id,
                "parent_ids": node.parent_ids,
                "status": node.status,
            }
            nodes_data.append(node_dict)

        # 序列化边（使用节点ID）
        edges_data = []
        for node_from, node_to in self.edges:
            if node_from.node_id and node_to.node_id:
                edges_data.append(
                    {
                        "from": node_from.node_id,
                        "to": node_to.node_id,
                    }
                )

        # 序列化图的元数据
        metadata = {
            "next_question_id": self._next_question_id,
            "retrieval_counters": self._retrieval_counters,
        }

        return {
            "nodes": nodes_data,
            "edges": edges_data,
            "metadata": metadata,
        }

    def to_json_string(self, indent: Optional[int] = None) -> str:
        """
        将 Graph 转换为 JSON 字符串。

        Args:
            indent: JSON 缩进级别，None 表示紧凑格式，2 或 4 表示格式化输出

        Returns:
            JSON 格式的字符串
        """
        return json.dumps(self.to_json(), indent=indent, ensure_ascii=False)

    @staticmethod
    def graph_json_to_graph(graph_json):
        """
        从 graph_json 字典重建 Graph 对象

        Args:
            graph_json: 图的 JSON 字典，包含 nodes 和 edges

        Returns:
            Graph: 重建的 Graph 对象
        """
        graph = Graph()

        # 恢复图的元数据（如果存在）
        if "metadata" in graph_json:
            metadata = graph_json["metadata"]
            graph._next_question_id = metadata.get("next_question_id", 1)
            graph._retrieval_counters = metadata.get("retrieval_counters", {})

        # 首先创建所有节点（但不注册，避免自动创建边）
        node_id_to_node = {}
        for node_data in graph_json.get("nodes", []):
            node = Node(
                node_type=node_data.get("node_type", "Question"),
                instruction=node_data.get("instruction"),
                result=node_data.get("result"),
                node_id=node_data.get("node_id"),
                parent_ids=node_data.get("parent_ids", []),
                status=node_data.get("status"),  # 恢复状态字段
            )
            # 直接添加到 nodes 和 id2node，但不调用 _register_node（避免自动创建边）
            graph.nodes.append(node)
            if node.node_id:
                graph.id2node[node.node_id] = node
                node_id_to_node[node.node_id] = node

        # 先清理所有节点的运行时属性（edges）和图的边列表，准备重建
        graph.edges.clear()
        for node in graph.nodes:
            node.edges.clear()

        # 然后根据 edges 创建边（优先使用 edges）
        if "edges" in graph_json and graph_json["edges"]:
            # 先清理所有节点的 parent_ids，准备根据 edges 重建
            for node in graph.nodes:
                node.parent_ids.clear()

            # 根据 edges 创建边，并同步更新 parent_ids
            for edge_data in graph_json["edges"]:
                from_id = edge_data.get("from")
                to_id = edge_data.get("to")
                if from_id in node_id_to_node and to_id in node_id_to_node:
                    from_node = node_id_to_node[from_id]
                    to_node = node_id_to_node[to_id]
                    # 使用 add_edge 确保边的双向关系正确建立
                    graph.add_edge(from_node, to_node)
        else:
            # 如果没有 edges，根据 parent_ids 创建边
            # 这种情况下，parent_ids 应该已经正确设置了
            for node in graph.nodes:
                for parent_id in node.parent_ids:
                    if parent_id in node_id_to_node:
                        parent_node = node_id_to_node[parent_id]
                        graph.add_edge(parent_node, node)

        return graph

    # ------------------------------------------------------------------ #
    # 拓扑排序后进行文本序列化
    # ------------------------------------------------------------------ #
    def graph_to_prompt_poto(
        self,
        root_node: Optional[Node] = None,
        include_retrieval_instruction: bool = False,
        include_retrieval_result: bool = False,
    ) -> str:
        """
        调用topological_sort_with_template，根据指定root节点返回以其为起点的拓扑排序的图结构描述文本序列。
        默认json_graph模板，默认不包含检索节点的instruction和result。

        :param root_node: 根结点，默认为None，表示从图中默认的根结点q0开始
        :param include_retrieval_instruction: 是否包含检索节点的instruction
        :param include_retrieval_result: 是否包含检索节点的result
        :return: 返回拓扑排序后图的文本描述（总是包含 result 信息）
        """
        return topological_sort_with_template(
            graph=self,
            root_node=root_node,
            output_template="graph_to_text",  # graph_to_text  json_graph  dag_template 三种
            include_retrieval_instruction=include_retrieval_instruction,
            include_retrieval_result=include_retrieval_result,
        )


# ---------------------------------------------------------------------------------------------
# 拓扑排序 进行序列化输出：有三种格式
# ---------------------------------------------------------------------------------------------

"""
graph_to_text 示例：
Question Graph Description:
Nodes:
  q0 (type=Question)
    instruction: "什么是AI？"
    result: "AI是人工智能的简称。"
  q1 (type=Question)
    instruction: "什么是机器学习？"
    result: "机器学习是人工智能的一个分支。"
  q2 (type=Question)
    instruction: "机器学习的常用算法有哪些？"
    result: "常用的算法包括决策树、支持向量机等。"

Edges:
  q0 --> q1
  q1 --> q2

---------------------------------------------------------------------------------------------

dag_template 示例：
Graph: 推理图 (DAG)
Nodes:
  Node 1 [ID: q0, level: 0]: 什么是AI？, result: AI是人工智能的简称。, depends_on: None
  Node 2 [ID: q1, level: 1]: 什么是机器学习？, result: 机器学习是人工智能的一个分支。, depends_on: q0
  Node 3 [ID: q2, level: 2]: 机器学习的常用算法有哪些？, result: 常用的算法包括决策树、支持向量机等。, depends_on: q1
  
---------------------------------------------------------------------------------------------
json_graph 示例：

[
  { "node_id": "q0", "node_type": "...", "instruction": "...", "result": "...", "topo_index": 0, "level": 0, "parent_ids": [] },
  { "node_id": "q1", "node_type": "...", "...": "...", "topo_index": 1, "level": 1, "parent_ids": ["q0"] },
  { "node_id": "q2", "node_type": "...", "...": "...", "topo_index": 2, "level": 2, "parent_ids": ["q1"] },
  ...
]


"""


def topological_sort_with_template(
    graph: Graph,
    root_node: Optional[Node] = None,
    output_template: str = "json_graph",  # 默认使用第一个模板
    include_retrieval_instruction: bool = False,
    include_retrieval_result: bool = False,
) -> str:
    """
    对图进行拓扑排序并生成序列化文本。

    整体流程：
    1. 节点过滤：根据参数决定包含哪些节点
    2. 拓扑排序：对过滤后的节点进行拓扑排序
    3. 格式转换：根据指定的模板生成序列化文本

    节点过滤逻辑：
    - 如果 include_retrieval_instruction 或 include_retrieval_result 为 True：
      * 包含所有Question节点
      * 只包含父问题节点状态为"processing"的Retrieval节点
      * 父问题节点状态为"completed"或"terminated"的Retrieval节点会被过滤掉
    - 如果两个参数都为 False：
      * 只包含Question节点，不包含任何Retrieval节点

    拓扑排序步骤：
    1. 计算入度：根据是否包含检索节点，计算相应的边关系
    2. 初始化队列：将所有入度为0的节点加入队列
    3. 迭代处理：从队列中取出节点，减少其子节点的入度，将新的入度为0的节点加入队列
    4. 环检测：如果排序后的节点数不等于过滤后的节点数，说明存在环

    输出模板：
    - 'graph_to_text': 结构化文本格式，包含Nodes和Edges两部分
    - 'dag_template': 单行格式，包含层级和依赖关系
    - 'json_graph': JSON数组格式，包含拓扑索引和层级信息

    注意事项：
    - root_node参数当前未使用（保留用于未来扩展）
    - 默认从q0节点开始（如果root_node为None）
    - Question节点的status字段会在输出中显示，Retrieval节点的status不显示
    - 检索节点的instruction和result字段根据参数决定是否包含

    :param graph: 当前图结构
    :param root_node: 根结点，默认为None，表示从图中默认的根结点q0开始（当前未使用）
    :param output_template: 输出模板类型，可选值：'graph_to_text'、'dag_template'、'json_graph'
    :param include_retrieval_instruction: 是否包含检索节点的instruction字段
    :param include_retrieval_result: 是否包含检索节点的result字段
    :return: 序列化后的文本字符串（格式取决于output_template）
    """

    # 确保图中至少有一个问题结点
    question_nodes = [node for node in graph.nodes if node.node_type == "Question"]
    if not question_nodes:
        return "No question nodes found in the graph."

    # 默认从根节点 q0 开始
    if root_node is None:
        root_node = graph.get_node("q0")  # q0是默认的根结点

    # 根据 include_retrieval_instruction 或 include_retrieval_result 决定是否包含检索节点
    include_retrieval = include_retrieval_instruction or include_retrieval_result

    # 根据 include_retrieval 决定要处理的节点
    if include_retrieval:
        # 只包含父节点状态为"processing"的检索节点
        all_nodes = []
        for node in graph.nodes:
            if node.node_type == "Question":
                all_nodes.append(node)
            elif node.node_type == "Retrieval":
                # 检查父问题节点的状态
                parent_question_nodes = [
                    p for p in graph.get_parent_nodes(node) if p.node_type == "Question"
                ]
                # 只包含父问题节点状态为"processing"的检索节点
                if parent_question_nodes and all(p.status == "processing" for p in parent_question_nodes):
                # if parent_question_nodes:  # 去掉视图投影（即展示所有节点）
                    all_nodes.append(node)
        node_id_to_node = {node.node_id: node for node in all_nodes if node.node_id}
    else:
        # 只包含 Question 节点
        all_nodes = question_nodes
        node_id_to_node = {
            node.node_id: node for node in question_nodes if node.node_id
        }

    # 步骤1: 拓扑排序，首先创建每个节点的入度计数器
    in_degree = {node.node_id: 0 for node in all_nodes if node.node_id}

    # 计算入度：遍历所有边，如果边的两个节点都在要处理的节点集合中，则增加子节点的入度
    for parent, child in graph.edges:
        if parent.node_id in node_id_to_node and child.node_id in node_id_to_node:
            if include_retrieval:
                # 包含检索节点时，所有边都计算
                in_degree[child.node_id] += 1
            else:
                # 不包含检索节点时，只计算 Question -> Question 的边
                if parent.node_type == "Question" and child.node_type == "Question":
                    in_degree[child.node_id] += 1

    # 步骤2: 初始化拓扑排序的队列（入度为0的节点）
    queue = deque()
    for node in all_nodes:
        if node.node_id and in_degree[node.node_id] == 0:
            queue.append(node)

    topo_order = []  # 存储拓扑排序结果

    # 步骤3: 使用队列进行拓扑排序
    while queue:
        current_node = queue.popleft()
        topo_order.append(current_node)

        # 遍历当前节点的所有子节点
        for parent, child in graph.edges:
            if parent == current_node and child.node_id in node_id_to_node:
                in_degree[child.node_id] -= 1
                if in_degree[child.node_id] == 0:
                    queue.append(child)

    # 确保没有环 (图应该是 DAG)
    if len(topo_order) != len(all_nodes):
        return "The graph contains a cycle and cannot be topologically sorted."

    # 根据模板选择输出格式（总是包含 result）
    if output_template == "graph_to_text":
        return _generate_graph_to_text(
            topo_order, graph, include_retrieval_instruction, include_retrieval_result
        )
    elif output_template == "dag_template":
        return _generate_dag_template(
            topo_order, graph, include_retrieval_instruction, include_retrieval_result
        )
    elif output_template == "json_graph":
        return _generate_json_graph(
            topo_order, graph, include_retrieval_instruction, include_retrieval_result
        )
    else:
        return "Unknown template type. Please choose either 'graph_to_text', 'dag_template', or 'json_graph'."


# graph_to_text 模板
def _generate_graph_to_text(
    topo_order: List[Node],
    graph: Graph,
    include_retrieval_instruction: bool = False,
    include_retrieval_result: bool = False,
) -> str:
    """
    生成 'Question Graph Description' 格式的序列化文本。

    整体思路：
    - 按照拓扑排序顺序，以结构化的文本格式展示图的节点和边信息
    - 输出格式：先列出所有节点（Nodes），再列出所有边（Edges）

    处理细节：
    1. 节点展示：
       - Question节点：总是显示完整信息（node_id, type, status, instruction, result）
       - Retrieval节点：根据 include_retrieval_instruction 和 include_retrieval_result 参数
         决定是否显示，如果两个参数都为False则跳过该节点
       - 状态字段：只显示Question节点的status，Retrieval节点不显示status

    2. 边展示：
       - 如果包含检索节点（include_retrieval=True）：显示所有边（包括Question->Retrieval,
         Retrieval->Question, Question->Question等）
       - 如果不包含检索节点：只显示Question->Question的边

    3. 节点过滤：
       - 注意：传入的topo_order已经经过过滤，只包含父节点状态为"processing"的检索节点
       - 如果检索节点的父问题节点状态不是"processing"，则不会出现在topo_order中

    :param topo_order: 拓扑排序后的节点列表（已过滤，只包含符合条件的检索节点）
    :param graph: 图结构
    :param include_retrieval_instruction: 是否包含检索节点的instruction字段
    :param include_retrieval_result: 是否包含检索节点的result字段
    :return: 序列化后的文本字符串
    """
    include_retrieval = include_retrieval_instruction or include_retrieval_result

    prompt_lines: List[str] = []
    prompt_lines.append("Question Graph Description:")
    prompt_lines.append("Nodes:")

    # 按照拓扑顺序列出节点，总是显示 result
    for node in topo_order:
        node_id = node.node_id or "-"
        result_text = "Empty" if node.result is None else node.result

        # 根据节点类型显示不同的信息
        node_type_label = node.node_type

        # 对于检索节点，根据参数决定是否显示instruction和result
        if node.node_type == "Retrieval":
            if not include_retrieval_instruction and not include_retrieval_result:
                continue  # 如果都不包含，跳过该节点
            prompt_lines.append(f"  {node_id} (type={node_type_label})")
            if include_retrieval_instruction:
                prompt_lines.append(f"    instruction: {node.instruction}")
            if include_retrieval_result:
                prompt_lines.append(f"    result: {result_text}")
        else:
            # Question节点总是显示所有信息，包括状态
            status_text = node.status if node.status else "None"
            prompt_lines.append(
                f"  {node_id} (type={node_type_label}, status={status_text})"
            )
            prompt_lines.append(f"    instruction: {node.instruction}")
            prompt_lines.append(f"    result: {result_text}")

    # 构造边列表
    prompt_lines.append("Edges:")
    topo_node_ids = {node.node_id for node in topo_order if node.node_id}

    for parent, child in graph.edges:
        if parent.node_id in topo_node_ids and child.node_id in topo_node_ids:
            if include_retrieval:
                # 包含检索节点时，显示所有边
                prompt_lines.append(f"  {parent.node_id} --> {child.node_id}")
            else:
                # 不包含检索节点时，只显示 Question -> Question 的边
                if parent.node_type == "Question" and child.node_type == "Question":
                    prompt_lines.append(f"  {parent.node_id} --> {child.node_id}")

    return "\n".join(prompt_lines)


# dag_template 模板
def _generate_dag_template(
    topo_order: List[Node],
    graph: Graph,
    include_retrieval_instruction: bool = False,
    include_retrieval_result: bool = False,
) -> str:
    """
    生成 'DAG with levels and dependencies' 格式的序列化文本。

    整体思路：
    - 按照拓扑排序顺序，以单行格式展示每个节点的完整信息
    - 每个节点一行，包含：节点索引、ID、类型、状态（仅Question）、层级、指令、结果、依赖关系
    - 格式：Node N [ID: xxx, type: xxx, status: xxx, level: N]: instruction, result: xxx, depends_on: xxx

    处理细节：
    1. 层级计算：
       - 如果包含检索节点（include_retrieval=True）：计算所有父节点的数量作为层级
       - 如果不包含检索节点：只计算Question类型父节点的数量作为层级

    2. 节点展示：
       - Question节点：显示完整信息（ID, type, status, level, instruction, result, depends_on）
       - Retrieval节点：根据参数决定显示instruction和result，如果都不显示则用"..."代替
       - 状态字段：只显示Question节点的status，Retrieval节点不显示status

    3. 节点过滤：
       - 如果检索节点的两个参数都为False，则跳过该节点（不计数，不显示）
       - 注意：传入的topo_order已经经过过滤，只包含父节点状态为"processing"的检索节点

    4. 节点索引：
       - 从1开始计数，只对实际显示的节点进行编号

    :param topo_order: 拓扑排序后的节点列表（已过滤，只包含符合条件的检索节点）
    :param graph: 图结构
    :param include_retrieval_instruction: 是否包含检索节点的instruction字段
    :param include_retrieval_result: 是否包含检索节点的result字段
    :return: 序列化后的文本字符串
    """
    include_retrieval = include_retrieval_instruction or include_retrieval_result

    prompt_lines: List[str] = []
    prompt_lines.append("Graph: 推理图 (DAG)")

    # 按照拓扑顺序列出节点，总是显示 result
    prompt_lines.append("Nodes:")
    level_map = {}
    node_index = 0
    for node in topo_order:
        # 对于检索节点，根据参数决定是否显示
        if node.node_type == "Retrieval":
            if not include_retrieval_instruction and not include_retrieval_result:
                continue  # 如果都不包含，跳过该节点

        node_index += 1
        # 计算当前节点的层级（只计算在 topo_order 中的父节点）
        # 如果包含检索节点，需要计算所有父节点；否则只计算 Question 父节点
        if include_retrieval:
            level = len(graph.get_parent_nodes(node))
        else:
            # 只计算 Question 类型的父节点
            question_parents = [
                p for p in graph.get_parent_nodes(node) if p.node_type == "Question"
            ]
            level = len(question_parents)

        level_map[node.node_id] = level
        result_text = "Empty" if node.result is None else node.result

        # 显示节点类型，总是包含 result
        node_type_label = node.node_type
        depends_on_str = ", ".join(node.parent_ids) if node.parent_ids else "None"

        # 对于检索节点，根据参数决定显示哪些信息
        if node.node_type == "Retrieval":
            instruction_str = (
                node.instruction if include_retrieval_instruction else "..."
            )
            result_str = result_text if include_retrieval_result else "..."
            prompt_lines.append(
                f"  Node {node_index} [ID: {node.node_id}, type: {node_type_label}, level: {level}]: {instruction_str}, result: {result_str}, depends_on: {depends_on_str}"
            )
        else:
            # Question节点总是显示所有信息，包括状态
            status_text = node.status if node.status else "None"
            prompt_lines.append(
                f"  Node {node_index} [ID: {node.node_id}, type: {node_type_label}, status: {status_text}, level: {level}]: {node.instruction}, result: {result_text}, depends_on: {depends_on_str}"
            )

    return "\n".join(prompt_lines)


# json_graph 模板
def _generate_json_graph(
    topo_order: List[Node],
    graph: Graph,
    include_retrieval_instruction: bool = False,
    include_retrieval_result: bool = False,
) -> str:
    """
    生成 JSON-Graph 格式的序列化文本，包含拓扑序列和层级。

    整体思路：
    - 将图结构转换为JSON数组格式，每个节点是一个JSON对象
    - 输出为格式化的JSON字符串（indent=2），便于阅读和解析
    - 包含拓扑索引（topo_index）和层级（level）信息，便于理解节点顺序和深度

    处理细节：
    1. 层级计算：
       - 先遍历所有节点计算层级映射（level_map）
       - 如果包含检索节点（include_retrieval=True）：计算所有父节点的数量
       - 如果不包含检索节点：只计算Question类型父节点的数量

    2. 节点数据构建：
       - 基础字段（所有节点都包含）：node_id, node_type, topo_index, level, parent_ids
       - Question节点：额外包含 instruction, result, status
       - Retrieval节点：根据参数决定是否包含 instruction 和 result
       - 状态字段：只包含Question节点的status，Retrieval节点不包含status字段

    3. 节点过滤：
       - 如果检索节点的两个参数都为False，则跳过该节点（不加入nodes_data）
       - 注意：传入的topo_order已经经过过滤，只包含父节点状态为"processing"的检索节点

    4. 拓扑索引：
       - topo_index从0开始，只对实际包含在输出中的节点进行编号
       - 如果跳过某些检索节点，索引仍然连续递增

    5. 结果处理：
       - 如果result为None，统一显示为"Empty"
       - 如果status为None，统一显示为"None"

    :param topo_order: 拓扑排序后的节点列表（已过滤，只包含符合条件的检索节点）
    :param graph: 图结构
    :param include_retrieval_instruction: 是否包含检索节点的instruction字段
    :param include_retrieval_result: 是否包含检索节点的result字段
    :return: JSON格式的字符串（格式化输出，indent=2）
    """
    include_retrieval = include_retrieval_instruction or include_retrieval_result

    # 计算层级映射
    level_map = {}
    for node in topo_order:
        if include_retrieval:
            level = len(graph.get_parent_nodes(node))
        else:
            question_parents = [
                p for p in graph.get_parent_nodes(node) if p.node_type == "Question"
            ]
            level = len(question_parents)
        level_map[node.node_id] = level

    # 构建节点数据列表
    nodes_data = []
    topo_index = 0
    for node in topo_order:
        # 对于检索节点，根据参数决定是否包含
        if node.node_type == "Retrieval":
            if not include_retrieval_instruction and not include_retrieval_result:
                continue  # 如果都不包含，跳过该节点

        node_dict = {
            "node_id": node.node_id,
            "node_type": node.node_type,
            "topo_index": topo_index,
            "level": level_map.get(node.node_id, 0),
            "parent_ids": node.parent_ids,
        }

        # 对于检索节点，根据参数决定是否包含instruction和result
        if node.node_type == "Retrieval":
            if include_retrieval_instruction:
                node_dict["instruction"] = node.instruction
            if include_retrieval_result:
                node_dict["result"] = (
                    node.result if node.result is not None else "Empty"
                )
        else:
            # Question节点总是包含所有属性，包括状态
            node_dict["instruction"] = node.instruction
            node_dict["result"] = node.result if node.result is not None else "Empty"
            node_dict["status"] = node.status if node.status else "None"

        nodes_data.append(node_dict)
        topo_index += 1

    # 返回JSON字符串
    return json.dumps(nodes_data, indent=2, ensure_ascii=False)
