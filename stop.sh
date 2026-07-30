#!/bin/bash
# LLM Subtitle 서버 종료 스크립트
# 포트 8000을 사용하는 프로세스를 종료합니다.

PID_FILE="/home/yht890/app/LLM_subtitle/server.pid"

echo "LLM Subtitle 서버를 종료합니다..."

if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    if kill -0 "$PID" 2>/dev/null; then
        kill "$PID"
        echo "서버가 정상적으로 종료되었습니다 (PID: $PID)"
    else
        echo "프로세스가 이미 종료되어 있습니다 (PID: $PID)"
    fi
    rm -f "$PID_FILE"
else
    # PID 파일이 없으면 포트 8000을 사용하는 프로세스를 찾아 종료
    PORT_PIDS=$(lsof -t -i:8000 2>/dev/null)
    if [ -n "$PORT_PIDS" ]; then
        echo $PORT_PIDS | xargs kill
        echo "포트 8000을 사용하던 프로세스가 종료되었습니다"
    else
        echo "실행 중인 서버가 없습니다"
    fi
fi
