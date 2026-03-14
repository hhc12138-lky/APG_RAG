"""
句子重排序服务包

提供 FastAPI 服务和客户端连接器。
"""

from Server.sentence_rerank_server.client import SentenceRerankClient, create_client
from Server.sentence_rerank_server.server import app

__all__ = ["SentenceRerankClient", "create_client", "app"]

