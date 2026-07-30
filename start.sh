#!/bin/bash
# LLM Subtitle 서버 시작 스크립트
# 포트: 8000, 백그라운드 실행 (nohup)

export LM_STUDIO_BASE_URL="http://100.106.32.126"

cd /home/yht890/app/LLM_subtitle || exit 1

LOG_FILE="/home/yht890/app/LLM_subtitle/server.log"
PID_FILE="/home/yht890/app/LLM_subtitle/server.pid"

# 이미 실행 중인지 확인
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        echo "서버가 이미 실행 중입니다 (PID: $OLD_PID)"
        exit 1
    else
        rm -f "$PID_FILE"
    fi
fi

echo "LLM Subtitle 서버를 시작합니다..."
nohup python3 main.py > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"

SERVER_PID=$(cat "$PID_FILE")
echo "서버가 백그라운드에서 실행 중입니다 (PID: $SERVER_PID)"
echo "로그 파일: $LOG_FILE"
sleep 2

# 서버 시작 확인
if kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "✅ 서버 시작 성공 (http://localhost:8000)"
else
    echo "❌ 서버 시작 실패. 로그를 확인하세요: $LOG_FILE"
    exit 1
fi
