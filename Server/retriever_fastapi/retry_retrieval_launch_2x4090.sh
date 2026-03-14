#!/bin/bash

# 不停重试启动 retrieval_launch_2*4090.sh，直到返回码为 0 才退出

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCH_SCRIPT="$SCRIPT_DIR/retrieval_launch_2*4090.sh"

while true; do
    echo "尝试启动检索服务脚本: $LAUNCH_SCRIPT"
    bash $LAUNCH_SCRIPT
    EXIT_CODE=$?

    if [ $EXIT_CODE -eq 0 ]; then
        echo "脚本执行成功，退出重试循环。"
        break
    else
        echo "脚本执行失败 (退出码: $EXIT_CODE)，继续重试..."
        sleep 3
    fi
done

