import uvicorn
from app.core.logger import get_logger
import os
from pathlib import Path

logger = get_logger(service="server")

def start_server():
    # 确保工作目录正确
    os.chdir(Path(__file__).parent)
    
    logger.info("Starting server...")
    logger.info(f"Working directory: {os.getcwd()}")

    # 固定为 1：与 APG_MAX_CONCURRENCY=20 配合，避免检索/重排序服务过载
    workers = 1

    uvicorn.run(
        "main:app",        # 使用模块路径
        host="0.0.0.0",
        port=5500,
        access_log=False,
        log_level="error",
        workers=workers,
        reload=False       # 关闭热重载，避免重载窗口导致短暂拒绝连接
    )

if __name__ == "__main__":
    start_server() 
