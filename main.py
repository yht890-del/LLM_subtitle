"""
LLM Subtitle — 영상 자막 번역 FastAPI 서버

영상 업로드 → 자막 감지 → (번입 제거 / 음성 인식) → LM Studio 번역 → 자막 번입
전 과정을 배치 처리하며, SSE를 통해 실시간 진행 상태를 푸시합니다.
"""

import asyncio
import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sse_starlette.sse import EventSourceResponse
from starlette.responses import StreamingResponse
from pydantic import BaseModel

# 서비스 임포트
from subtitle_detector import detect_subtitles
from whisper_service import transcribe_video, NoAudioTrackError, _log_gpu_memory
from translate_service import TranslateService
from ffmpeg_service import burn_subtitles
from subtitle_remover import remove_hardcoded_subtitles

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ─── 앱 설정 ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="LLM Subtitle Translator", version="1.0.0")

# 정적 파일 및 템플릿 마운트
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# LM Studio 번역 서비스 인스턴스
translate_service = TranslateService(
    base_url=os.environ.get("LM_STUDIO_BASE_URL", "http://100.106.32.126"),
    port=int(os.environ.get("LM_STUDIO_PORT", 1234)),
)

# ─── 상태 관리 ──────────────────────────────────────────
# file_id → {filename, stage, progress, message, status, created_at}
file_statuses: Dict[str, dict] = {}

# SSE 구독자 큐 (asyncio.Queue) — 각 연결별로 하나씩 생성
sse_queues: Dict[str, asyncio.Queue] = {}


# ─── Pydantic 모델 ──────────────────────────────────────
class LMStudioTestRequest(BaseModel):
    base_url: str = "http://100.106.32.126"
    port: int = 1234


class TranslateStartRequest(BaseModel):
    file_ids: list[str]
    lm_studio_base_url: str = "http://100.106.32.126"
    lm_studio_port: int = 1234
    model_name: Optional[str] = None
    vision_model: Optional[str] = None
    whisper_model_size: str = "small"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "float16"


class StatusResponse(BaseModel):
    file_id: str
    filename: str
    stage: str
    progress: int
    message: str
    status: str  # pending | processing | done | error
    created_at: str


# ─── SSE 헬퍼 ───────────────────────────────────────────
async def send_sse_event(file_id: str, data: dict, event_type: str = "file_status"):
    """
    모든 SSE 구독자에게 이벤트를 브로드캐스트합니다.
    event_type: 이벤트 타입 (기본값 file_status, completed 또는 error_msg 가능)
    """
    event_data = {**data}
    if file_id is not None:
        event_data["file_id"] = file_id
    event_json = json.dumps(event_data, ensure_ascii=False)
    logger.info("SSE 이벤트 발송: type=%s, file_id=%s, stage=%s", event_type, file_id, data.get("stage"))
    for queue in sse_queues.values():
        await queue.put(f"event: {event_type}\ndata: {event_json}\n\n")


async def update_status(file_id: str, stage: str, progress: int, message: str, extra: dict = None):
    """
    파일별 상태를 업데이트하고 SSE 이벤트를 발송합니다.
    stage 값을 프론트엔드가 기대하는 status 값으로 매핑합니다.
    extra: 선택적 추가 필드 (output_video_url, output_srt_url 등) — SSE 이벤트와 상태 딕셔너리에 병합됩니다.
    """
    # stage → status 매핑
    STATUS_MAP = {
        "detecting": "running",
        "removing": "running",
        "transcribing": "running",
        "translating": "running",
        "burning": "running",
        "done": "done",
        "error": "error",
        "pending": "idle",
    }
    status = STATUS_MAP.get(stage, "running")

    filename = file_statuses.get(file_id, {}).get("filename", "")
    if file_id in file_statuses:
        file_statuses[file_id].update({
            "stage": stage,
            "progress": progress,
            "message": message,
        })
        # extra 필드가 있으면 상태 딕셔너리에 병합
        if extra:
            file_statuses[file_id].update(extra)
    sse_data = {
        "status": status,
        "stage": stage,
        "progress": progress,
        "message": message,
        "filename": filename,
    }
    # extra 필드가 있으면 SSE 이벤트에도 포함
    if extra:
        sse_data.update(extra)
    await send_sse_event(file_id, sse_data)


# ─── 번역 파이프라인 ─────────────────────────────────────
def _create_srt_file(
    texts: list[str],
    time_ranges: list[tuple[float, float]],
) -> str:
    """
    번역된 텍스트와 시간대를 사용하여 .srt 파일을 생성합니다.

    Returns:
        생성된 .srt 파일 경로
    """
    srt_path = OUTPUT_DIR / f"{uuid.uuid4().hex}.srt"

    lines = []
    for idx, (text, (start, end)) in enumerate(zip(texts, time_ranges), start=1):
        start_str = _format_srt_time(start)
        end_str = _format_srt_time(end)
        lines.append(f"{idx}")
        lines.append(f"{start_str} --> {end_str}")
        lines.append(text)
        lines.append("")

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return str(srt_path)


def _format_srt_time(seconds: float) -> str:
    """
    초(부동소수점)를 SRT 시간대 형식(HH:MM:SS,mmm)으로 변환합니다.
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _incremental_srt_write(
    srt_path: str,
    texts: list[str],
    time_ranges: list[tuple[float, float]],
    start_index: int,
):
    """
    번역된 세그먼트를 SRT 파일에 점진적으로 추가 씁니다.

    Args:
        srt_path: .srt 파일 경로
        texts: 번역된 텍스트 목록 (현재 배치)
        time_ranges: 시간대 목록 (현재 배치)
        start_index: 시작 인덱스 (1-based, 이전 배치 누적 개수 + 1)
    """
    with open(srt_path, "a", encoding="utf-8") as f:
        for idx, (text, (start, end)) in enumerate(zip(texts, time_ranges), start=start_index):
            start_str = _format_srt_time(start)
            end_str = _format_srt_time(end)
            f.write(f"{idx}\n")
            f.write(f"{start_str} --> {end_str}\n")
            f.write(f"{text}\n")
            f.write("\n")


async def process_video(video_path: str, file_id: str, translate_svc: TranslateService, kwargs_dict: dict):
    """
    단일 영상에 대한 전체 번역 파이프라인을 실행합니다.

    단계:
      1. 자막 감지
      2a. 번입 자막 있으면 제거 + OCR 인식 (Whisper)
      2b. 자막 없으면 음성 인식 (Whisper)
      3. LM Studio로 한국어 번역
      4. .srt 파일 생성
      5. 자막 번입
    """
    filename = os.path.basename(video_path)
    model_name = kwargs_dict.get("model_name")
    vision_model = kwargs_dict.get("vision_model")
    if vision_model is None:
        vision_model = model_name
    whisper_model_size = kwargs_dict.get("whisper_model_size", "small")
    whisper_device = kwargs_dict.get("whisper_device", "cuda")
    whisper_compute_type = kwargs_dict.get("whisper_compute_type", "float16")

    logging.info("번역 파이프라인 시작 | file_id=%s, filename=%s", file_id, filename)

    # GPU 메모리 추적: 파이프라인 시작
    gpu_prev = _log_gpu_memory(f"[{filename}] 파이프라인_시작")

    try:
        # ── 1. 자막 감지 ────────────────────────────────
        await update_status(file_id, "detecting", 5, f"[{filename}] 자막 감지 중...")

        def subtitle_progress(stage: str, progress: int, message: str):
            # detect_subtitles 내부 진행률을 파이프라인 전체 5~10%로 매핑
            asyncio.create_task(update_status(file_id, "detecting", progress,
                                              f"[{filename}] {message}"))

        subtitle_info = await detect_subtitles(
            video_path,
            vision_model=vision_model,
            on_progress=subtitle_progress,
        )
        await update_status(file_id, "detecting", 10,
                           f"[{filename}] 자막 감지 완료 (유형: {subtitle_info.subtitle_type})")
        gpu_prev = _log_gpu_memory(f"[{filename}] 감지_완료", gpu_prev)

        current_video_path = video_path
        text_lines: list[str] = []
        time_ranges: list[tuple[float, float]] = []

        # ── 2a. 번입 자막 제거 + 음성 인식 ───────────────
        if subtitle_info.subtitle_type == "hardcoded":
            await update_status(file_id, "removing", 15,
                               f"[{filename}] 번입 자막 제거 중...")

            cleaned_path = OUTPUT_DIR / f"cleaned_{file_id}_{filename}"

            def removing_progress(progress: int, message: str):
                # inpainting 내부 0~100% → 파이프라인 15~25%로 매핑
                mapped_progress = 15 + int(progress * 0.10)
                asyncio.create_task(update_status(file_id, "removing", mapped_progress,
                                                  f"[{filename}] {message}"))

            removal_result = await remove_hardcoded_subtitles(
                video_path=str(video_path),
                output_path=str(cleaned_path),
                subtitle_region=subtitle_info.subtitle_region,
                on_progress=removing_progress,
            )

            if not removal_result.success:
                # 제거 실패 시 원본 사용
                logger.warning("자막 제거 실패: %s, 원본 사용", removal_result.error_message)
                current_video_path = video_path
            else:
                current_video_path = str(removal_result.output_path)

            await update_status(file_id, "removing", 25,
                               f"[{filename}] 번입 자막 제거 완료")
            gpu_prev = _log_gpu_memory(f"[{filename}] 제거_완료", gpu_prev)

        # ── 2b. 음성 인식 (자막 없거나 번입 제거 후) ──────
        if subtitle_info.subtitle_type in ("none", "hardcoded"):
            await update_status(file_id, "transcribing", 30,
                               f"[{filename}] 음성 인식 시작...")

            async def whisper_progress(stage: str, progress: int, message: str):
                # Whisper 내부 진행률을 파이프라인 전체 진행률로 매핑
                # Whisper 내부 0~100% → 파이프라인 30~55%
                mapped_progress = 30 + int(progress * 0.25)
                asyncio.create_task(update_status(file_id, "transcribing", mapped_progress,
                                                  f"[{filename}] {message}"))

            whisper_result = await transcribe_video(
                video_path=current_video_path,
                model_size=whisper_model_size,
                device=whisper_device,
                compute_type=whisper_compute_type,
                on_progress=whisper_progress,
            )

            text_lines = [seg["text"] for seg in whisper_result.segments]
            time_ranges = [(seg["start"], seg["end"]) for seg in whisper_result.segments]
            await update_status(file_id, "transcribing", 55,
                               f"[{filename}] 음성 인식 완료 ({len(text_lines)}개 세그먼트)")
            gpu_prev = _log_gpu_memory(f"[{filename}] 인식_완료", gpu_prev)

        # 내장 자막인 경우 바로 텍스트/시간대 사용
        elif subtitle_info.subtitle_type == "embedded":
            text_lines = subtitle_info.text_lines
            time_ranges = subtitle_info.time_ranges

        if not text_lines:
            await update_status(file_id, "error", 0,
                               f"[{filename}] 추출된 텍스트가 없습니다")
            file_statuses[file_id]["status"] = "error"
            return

        # ── 3. LM Studio 번역 (배치 처리) + 점진적 SRT 저장 ───
        await update_status(file_id, "translating", 60,
                           f"[{filename}] 한국어 번역 시작...")

        total_lines = len(text_lines)
        batch_size = 5  # 배치 크기: 한 번에 5개 텍스트 전송

        # SRT 파일 미리 생성 (빈 파일) — 점진적 저장을 위해
        srt_path = OUTPUT_DIR / f"{uuid.uuid4().hex}.srt"
        srt_path.touch()

        translated_count = 0

        for i in range(0, total_lines, batch_size):
            batch_end = min(i + batch_size, total_lines)
            batch_texts = text_lines[i:batch_end]

            # 배치 번역 요청 — 전체 텍스트 목록을 전달하여 이전 세그먼트 컨텍스트 활용
            batch_translated = await translate_svc.translate_batch(
                texts=batch_texts,
                model=model_name,
                batch_size=len(batch_texts),
                all_texts=text_lines,  # 전체 텍스트 목록으로 컨텍스트 제공
            )

            # 해당 배치의 시간대 추출
            batch_time_ranges = time_ranges[i:batch_end]

            # 즉시 SRT 파일에 점진적 저장 (메모리 최적화)
            _incremental_srt_write(
                str(srt_path),
                batch_translated,
                batch_time_ranges,
                start_index=translated_count + 1,
            )
            translated_count += len(batch_translated)

            # 번역 진행률: 60~80% (20% 범위)
            prog = 60 + int(batch_end / total_lines * 20)
            await update_status(file_id, "translating", prog,
                               f"[{filename}] 번역 {batch_end}/{total_lines}")

        gpu_prev = _log_gpu_memory(f"[{filename}] 번역_완료", gpu_prev)

        # ── 4. 자막 번입 (SRT 파일은 이미 점진적으로 생성됨) ───
        await update_status(file_id, "burning", 80,
                           f"[{filename}] 자막 번입 시작...")

        # ── 5. 자막 번입 ─────────────────────────────────
        output_filename = f"translated_{filename}"
        output_path = OUTPUT_DIR / output_filename

        await burn_subtitles(
            video_path=current_video_path,
            srt_path=srt_path,
            output_path=str(output_path),
        )

        # 자막 번입 완료 확인
        await update_status(file_id, "burning", 95,
                           f"[{filename}] 자막 번입 완료")
        gpu_prev = _log_gpu_memory(f"[{filename}] 번입_완료", gpu_prev)

        # 완료 — output URL 포함하여 상태 업데이트
        file_statuses[file_id]["output_path"] = str(output_path)
        file_statuses[file_id]["srt_path"] = srt_path
        await update_status(
            file_id, "done", 100,
            f"[{filename}] 번역 완료!",
            extra={
                "output_video_url": f"/api/download/{output_filename}",
                "output_srt_url": f"/api/download-srt/{Path(srt_path).name}",
            },
        )
        file_statuses[file_id]["status"] = "done"

        # GPU 메모리: 파이프라인 완료 (최종)
        _log_gpu_memory(f"[{filename}] 파이프라인_완료", gpu_prev)

    except NoAudioTrackError as e:
        logger.warning("오디오 트랙 없음: %s", str(e))
        await update_status(file_id, "error", 0,
                           f"[{filename}] 오디오가 없습니다 — 이 영상에는 오디오 트랙이 포함되어 있지 않습니다.")
        # error_msg 이벤트 별도 발송 — 프론트엔드가 전용 핸들러로 처리
        await send_sse_event(
            file_id,
            {"type": "error_msg", "message": f"[{filename}] 오디오가 없습니다 — 이 영상에는 오디오 트랙이 포함되어 있지 않습니다."},
            event_type="error_msg",
        )
        file_statuses[file_id]["status"] = "error"
    except Exception as e:
        logger.exception("번역 파이프라인 오류: %s", str(e))
        await update_status(file_id, "error", 0,
                           f"[{filename}] 오류: {str(e)}")
        # error_msg 이벤트 별도 발송 — 프론트엔드가 전용 핸들러로 처리
        await send_sse_event(
            file_id,
            {"type": "error_msg", "message": f"[{filename}] 오류: {str(e)}"},
            event_type="error_msg",
        )
        file_statuses[file_id]["status"] = "error"


# ─── 엔드포인트 ──────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def main_page(request: Request):
    """메인 페이지 렌더링."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/upload")
async def upload_video(files: list[UploadFile] = File(...)):
    """
    영상 파일 업로드 (다중 파일 지원).
    uploads/ 디렉토리에 저장하고 file_id를 반환합니다.
    """
    uploaded_files = []

    for file in files:
        if not file.filename:
            continue

        # 고유 파일명 생성
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_name = f"{timestamp}_{uuid.uuid4().hex[:8]}_{file.filename}"
        file_path = UPLOAD_DIR / unique_name

        # 파일 저장 (chunk 기반 스트리밍 — 대용량 영상 메모리 최적화)
        chunk_size = 8192 * 8192  # 8MB
        file_size = 0
        with open(file_path, "wb") as f:
            while True:
                chunk = await file.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                file_size += len(chunk)

        file_id = uuid.uuid4().hex
        file_statuses[file_id] = {
            "filename": file.filename,
            "file_path": str(file_path),
            "stage": "pending",
            "progress": 0,
            "message": "대기 중",
            "status": "pending",
            "created_at": datetime.now().isoformat(),
            "output_path": None,
            "srt_path": None,
        }

        uploaded_files.append({
            "file_id": file_id,
            "filename": file.filename,
            "size": file_size,
        })

        # 업로드 완료 후 즉시 SSE 이벤트 발송
        await update_status(file_id, "pending", 0, f"[{file.filename}] 대기 중")

    return JSONResponse({"uploaded": uploaded_files, "count": len(uploaded_files)})


@app.post("/api/lm-studio/test")
async def test_lm_studio(req: LMStudioTestRequest):
    """
    LM Studio 연결 테스트.
    요청에 base_url/port가 있으면 임시로 설정을 변경합니다.
    """
    # 서비스 URL 업데이트
    translate_service.base_url = f"{req.base_url}:{req.port}"

    is_connected = await translate_service.test_connection()

    return JSONResponse({
        "connected": is_connected,
        "url": translate_service.base_url,
    })


@app.get("/api/lm-studio/models")
async def list_models(url: str = "http://localhost", port: int = 1234):
    """
    LM Studio에서 사용 가능한 모델 목록 조회.
    쿼리 파라미터로 url/port를 받아 동적으로 base_url을 업데이트합니다.
    LM Studio 원본 API 응답 구조 ({"data": [{"id": "...", ...}, ...]})를 그대로 반환합니다.
    """
    translate_service.base_url = f"{url}:{port}"
    try:
        import httpx
        # URL에 프로토콜이 없으면 추가
        base_url = translate_service.base_url
        if not base_url.startswith(("http://", "https://")):
            base_url = f"http://{base_url}"
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{base_url}/v1/models")
            response.raise_for_status()
            return JSONResponse(response.json())
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"모델 조회 실패: {str(e)}")


@app.post("/api/translate/start")
async def start_translation(req: TranslateStartRequest):
    """
    번역 작업 시작 (배치 처리).
    지정된 file_ids에 대해 백그라운드 태스크로 파이프라인을 실행합니다.
    즉시 응답을 반환하고, 실제 번역 작업은 비동기적으로 진행됩니다.
    """
    # 서비스 URL 업데이트
    translate_service.base_url = f"{req.lm_studio_base_url}:{req.lm_studio_port}"

    # 파일 상태 확인
    valid_ids = []
    for fid in req.file_ids:
        if fid not in file_statuses:
            continue
        fs = file_statuses[fid]
        if fs["status"] == "processing":
            continue  # 이미 처리 중인 파일은 건너뜀
        fs["status"] = "processing"
        valid_ids.append(fid)
        # 번역 시작 시 즉시 SSE 이벤트 발송
        await update_status(fid, "detecting", 0, f"[{fs['filename']} 처리 시작]")

    if not valid_ids:
        return JSONResponse({"message": "처리할 파일이 없습니다", "tasks_started": 0})

    # 백그라운드 태스크로 병렬 실행 (즉시 응답 반환)
    tasks = []
    for fid in valid_ids:
        file_path = file_statuses[fid]["file_path"]

        async def _wrapped_process(fid: str, path: str):
            """process_video 호출을 try-except로 감싸서 실패 시 상태 error 설정"""
            try:
                await process_video(path, fid, translate_service, {
                    "model_name": req.model_name,
                    "vision_model": req.vision_model,
                    "whisper_model_size": req.whisper_model_size,
                    "whisper_device": req.whisper_device,
                    "whisper_compute_type": req.whisper_compute_type,
                })
            except Exception as e:
                logger.exception("번역 태스크 예외: file_id=%s, error=%s", fid, str(e))
                await update_status(fid, "error", 0, f"[{file_statuses[fid]['filename']}] 오류: {str(e)}")
                file_statuses[fid]["status"] = "error"

        task = asyncio.create_task(_wrapped_process(fid, file_path))
        tasks.append(task)

    # 모든 태스크 완료 감시용 백그라운드 태스크 — 예외 처리 포함
    async def _watch_completion(tasks: list, count: int):
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            # 개별 태스크에서 이미 예외를 처리했으므로 여기서는 완료 이벤트만 발송
            await send_sse_event(
                None,
                {"type": "completed", "message": f"전체 번역 작업 완료 ({count}개 파일)"},
                event_type="completed",
            )
        except Exception as e:
            logger.exception("태스크 감시 예외: %s", str(e))
            await send_sse_event(
                None,
                {"type": "error_msg", "message": f"번역 작업 중 오류 발생: {str(e)}"},
                event_type="error_msg",
            )

    asyncio.create_task(_watch_completion(tasks, len(valid_ids)))

    return JSONResponse({"message": "번역 작업 시작됨", "tasks_started": len(valid_ids)})


@app.get("/api/status")
async def get_status(file_id: Optional[str] = None):
    """
    파일별 진행 상태 조회.
    file_id가 지정되면 해당 파일만, 없으면 전체 상태를 반환합니다.
    """
    if file_id:
        if file_id not in file_statuses:
            raise HTTPException(status_code=404, detail="파일 ID를 찾을 수 없습니다")
        return JSONResponse(file_statuses[file_id])

    # 전체 상태 반환
    statuses = []
    for fid, fs in file_statuses.items():
        statuses.append({
            "file_id": fid,
            "filename": fs["filename"],
            "stage": fs["stage"],
            "progress": fs["progress"],
            "message": fs["message"],
            "status": fs["status"],
            "created_at": fs["created_at"],
        })
    return JSONResponse({"statuses": statuses, "count": len(statuses)})


@app.get("/api/sse/events")
async def sse_events():
    """
    SSE 실시간 상태 푸시.
    연결 시 고유 큐를 생성하고, 이벤트가 도착할 때까지 스트리밍합니다.
    """
    queue_id = uuid.uuid4().hex
    queue: asyncio.Queue = asyncio.Queue()
    sse_queues[queue_id] = queue

    async def event_generator():
        try:
            while True:
                try:
                    # send_sse_event가 이미 SSE 형식 문자열을 큐에 넣음
                    sse_chunk = await asyncio.wait_for(queue.get(), timeout=30.0)
                    yield sse_chunk
                except asyncio.TimeoutError:
                    # 하트비트 — 연결 유지
                    yield f"event: file_status\ndata: {json.dumps({'type': 'heartbeat'})}\n\n"
        except Exception as e:
            logger.exception("SSE generator error: %s", e)
        finally:
            sse_queues.pop(queue_id, None)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/download/{filename}")
def download_video(filename: str):
    """
    결과 영상 다운로드.
    outputs/ 디렉토리에서 파일을 찾아 반환합니다.
    """
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="파일을 찾을 수 없습니다")
    return FileResponse(str(file_path), media_type="video/mp4", filename=filename)


@app.get("/api/download-srt/{filename}")
def download_srt(filename: str):
    """
    .srt 자막 파일 다운로드.
    outputs/ 디렉토리에서 파일을 찾아 반환합니다.
    """
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="자막 파일을 찾을 수 없습니다")
    return FileResponse(str(file_path), media_type="application/x-subrip", filename=filename)


# ─── graceful shutdown ──────────────────────────────────
@app.on_event("shutdown")
async def shutdown_event():
    """
    서버 종료 시 진행 중인 모든 번역 태스크가 완료되도록 대기하고,
    TranslateService의 httpx 클라이언트를 닫습니다.
    """
    # 진행 중인 작업 완료 대기
    pending = asyncio.all_tasks()
    current = asyncio.current_task()
    pending.discard(current)
    if pending:
        logger.info("서버 종료: %d개 진행 중 작업 완료 대기...", len(pending))
        await asyncio.gather(*pending, return_exceptions=True)
        logger.info("모든 진행 중 작업 완료")

    # TranslateService의 httpx.AsyncClient 닫기
    try:
        await translate_service.close()
        logger.info("TranslateService 클라이언트 닫음")
    except Exception as e:
        logger.warning("TranslateService 클라이언트 닫기 실패: %s", e)


# ─── 실행 ────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
