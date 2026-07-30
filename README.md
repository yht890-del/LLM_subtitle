# LLM Subtitle Translator

LLM 기반 영상 자막 번역 서버입니다. 영상을 업로드하면 자동으로 자막을 감지하고, 번입을 제거하며, 음성을 인식한 후 AI로 번역하고, 최종적으로 번역된 자막을 번입합니다.

## 주요 기능

- 🎯 **자막 감지**: RapidOCR + 비전 모델로 영상 내 기존 자막 영역 자동 감지
- 🧹 **번입 제거**: LaMa inpainting으로 기존 자막을 자연스럽게 제거 (병렬 처리)
- 🎙️ **음성 인식**: faster-whisper 기반 음성→텍스트 변환 (VAD 필터, GPU 메모리 모니터링)
- 🌐 **AI 번역**: LM Studio HTTP API를 통한 다국어 번역 (배치 처리, 연결 풀링)
- 📝 **자막 번입**: FFmpeg libx264 인코딩으로 번역된 자막을 영상에 번입
- ⚡ **실시간 진행 상황**: SSE(Server-Sent Events) 스트리밍으로 실시간 상태 전송

## 기술 스택

| 영역 | 기술 |
|------|------|
| 웹 프레임워크 | FastAPI + Uvicorn (SSE 스트리밍) |
| 음성 인식 | faster-whisper (VAD 필터, GPU 메모리 모니터링) |
| 자막 감지 | RapidOCR + 비전 모델 |
| 번입 제거 | LaMa inpainting (병렬 처리) |
| 번역 | LM Studio HTTP API (httpx 연결 풀링, 배치 처리) |
| 영상 처리 | FFmpeg (libx264, CRF 28) |

## 프로젝트 구조

```
LLM_subtitle/
├── main.py              # FastAPI 서버, 파이프라인 오케스트레이션
├── whisper_service.py   # 음성 인식 서비스
├── subtitle_detector.py # 자막 감지 서비스
├── subtitle_remover.py  # 번입 제거 서비스
├── translate_service.py # AI 번역 서비스
├── ffmpeg_service.py    # 영상 번입 서비스
├── start.sh             # 서버 시작 스크립트
├── stop.sh              # 서버 종료 스크립트
├── requirements.txt     # Python 의존성
├── .env.example         # 설정 템플릿
├── uploads/             # 업로드 영상 폴더
└── outputs/             # 출력 영상 폴더
```

## 설치 방법

### 1. 저장소 클론

```bash
git clone <저장소 URL>
cd LLM_subtitle
```

### 2. 가상 환경 설정

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. 의존성 설치

```bash
pip install -r requirements.txt
```

### 4. 설정 파일 준비

```bash
cp .env.example .env
# .env 파일 편집하여 LM Studio 주소, API 설정 등 수정
```

### 5. 서버 실행

```bash
chmod +x start.sh stop.sh
./start.sh
```

서버는 기본으로 `http://localhost:8000`에서 실행됩니다.

## 사용 방법

### 웹 UI

브라우저에서 `http://localhost:8000`에 접속하여 영상을 업로드하고 번역 작업을 시작할 수 있습니다.

### API 호출

```bash
curl -X POST http://localhost:8000/api/translate/start \
  -F "file=@video.mp4" \
  -F "source_lang=ko" \
  -F "target_lang=en"
```

## 아키텍처

```
┌─────────────┐     ┌──────────────────┐
│   웹 UI /    │────▶│   FastAPI 서버    │
│   API 클라이언트 │     │  (main.py)       │
└─────────────┘     └──────────────────┘
                           │
              ┌────────────▼────────────┐
              │   파이프라인 단계          │
              │                         │
              │  1. 자막 감지            │◀── subtitle_detector.py
              │  2. 번입 제거            │◀── subtitle_remover.py (LaMa)
              │  3. 음성 인식            │◀── whisper_service.py
              │  4. AI 번역              │◀── translate_service.py (LM Studio)
              │  5. 자막 번입            │◀── ffmpeg_service.py
              └─────────────────────────┘
                           │
              ┌────────────▼────────────┐
              │   출력 영상             │
              │   (outputs/)            │
              └─────────────────────────┘
```

## 시스템 요구 사항

- Python 3.10 이상
- CUDA 지원 GPU (Whisper, LaMa inpainting용)
- LM Studio 실행 중 (번역 API 제공)
- FFmpeg 설치

## 라이선스

MIT License
