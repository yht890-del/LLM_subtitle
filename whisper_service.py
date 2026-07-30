"""
Whisper 음성 인식 서비스

faster-whisper를 사용하여 영상에서 음성을 텍스트로 변환합니다.
ffmpeg를 통해 오디오를 추출한 후, GPU(cuda) 우선으로 처리하며 실패 시 cpu 폴백합니다.
"""

import asyncio
import logging
import os
import tempfile
from typing import Dict, List

from dataclasses import dataclass, field

try:
    import psutil
except ImportError:
    psutil = None

import subprocess

from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions

logger = logging.getLogger(__name__)


class NoAudioTrackError(Exception):
    """
    영상에 오디오 트랙이 없을 때 발생하는 예외.
    SSE를 통해 사용자에게 명확한 에러 메시지를 전달하기 위해 사용합니다.
    """


def _get_memory_mb() -> float:
    """
    현재 프로세스의 메모리 사용량(MB)을 반환합니다.
    psutil이 설치되어 있으면 RSS를, 없으면 resource 모듈을 사용합니다.
    """
    if psutil is not None:
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    else:
        import resource

        # resource.getrusage 반환값: ru_maxrss는 Linux에서 KB 단위
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_maxrss / 1024


def _get_gpu_memory_mb() -> tuple[float, float]:
    """
    GPU 메모리 사용량을 반환합니다.

    Returns
    -------
    tuple[float, float] : (사용량_MB, 총용량_MB)
        GPU 미존재 또는 조회 실패 시 (0.0, 0.0)을 반환합니다.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
        )
        if result.returncode != 0:
            logger.debug("nvidia-smi 조회 실패: %s", result.stderr.decode().strip())
            return (0.0, 0.0)

        # 여러 GPU가 있을 경우 첫 번째 GPU만 사용
        line = result.stdout.decode().strip().split("\n")[0]
        parts = [p.strip() for p in line.split(",")]

        if len(parts) >= 2:
            used_str = parts[0].replace("[N/A]", "0")
            total_str = parts[1].replace("[N/A]", "0")
            return (float(used_str), float(total_str))

        return (0.0, 0.0)
    except subprocess.TimeoutExpired:
        logger.debug("nvidia-smi 조회 타임아웃")
        return (0.0, 0.0)
    except Exception as e:
        logger.debug("GPU 메모리 조회 오류: %s", str(e))
        return (0.0, 0.0)


# GPU 메모리 누수 감지 임계값 (MB)
_GPU_MEMORY_LEAK_THRESHOLD_MB = 200

# 이전 단계의 GPU 메모리 사용량을 추적하기 위한 모듈 레벨 변수
_gpu_memory_history: List[float] = []


def _log_gpu_memory(stage_name: str, previous_used_mb: float | None = None) -> float:
    """
    현재 GPU 메모리 사용량을 로깅하고, 누수 의심 시 경고를 출력합니다.

    Parameters
    ----------
    stage_name : 단계 이름 (예: '자막_감지', '음성_인식' 등)
    previous_used_mb : 이전 단계의 GPU 메모리 사용량. None이면 첫 호출로 간주.

    Returns
    -------
    float : 현재 GPU 메모리 사용량(MB) — 다음 단계에서 previous_used_mb로 전달 가능
    """
    current_used, total = _get_gpu_memory_mb()

    if total > 0:
        logger.info(
            "GPU 메모리 — [%s] 사용 %.1fMB / 총 %.1fMB",
            stage_name,
            current_used,
            total,
        )

        # 누수 감지: 이전 단계 대비 임계값 이상 증가
        if previous_used_mb is not None and previous_used_mb > 0:
            diff = current_used - previous_used_mb
            if diff > _GPU_MEMORY_LEAK_THRESHOLD_MB:
                logger.warning(
                    "⚠️ GPU 메모리 누수 의심 — [%s] 이전 대비 +%.1fMB 증가 (임계값: %dMB)",
                    stage_name,
                    diff,
                    _GPU_MEMORY_LEAK_THRESHOLD_MB,
                )
            elif diff < -_GPU_MEMORY_LEAK_THRESHOLD_MB:
                logger.info(
                    "GPU 메모리 정상 반환 — [%s] 이전 대비 %.1fMB 감소",
                    stage_name,
                    abs(diff),
                )
    else:
        logger.debug("GPU 미검출 또는 비활성화 — GPU 메모리 로깅 스킵")

    return current_used


@dataclass
class WhisperResult:
    """음성 인식 결과 데이터 클래스."""

    segments: List[Dict]  # 각 세그먼트에 text, start, end 포함
    detected_language: str


def _load_model(model_size: str, device: str, compute_type: str) -> WhisperModel:
    """
    Whisper 모델을 로드합니다.

    GPU(cuda)를 우선 시도하고, 실패 시 cpu로 폴백합니다.

    Parameters
    ----------
    model_size : 모델 크기 (tiny, small, medium, large-v3 등)
    device : 사용 장치 (cuda 또는 cpu)
    compute_type : 연산 정밀도 (float16, int8, float32 등)

    Returns
    -------
    WhisperModel : 로드된 모델 인스턴스
    """
    try:
        logger.info(
            "Whisper 모델 로드 시도 — 크기=%s, 장치=%s, 정밀도=%s",
            model_size,
            device,
            compute_type,
        )
        model = WhisperModel(
            model_size, device=device, compute_type=compute_type, num_workers=2
        )
        logger.info("Whisper 모델 GPU(cuda)로 성공적으로 로드됨")
        return model
    except Exception as e:
        logger.warning(
            "GPU(cuda) 모델 로드 실패 (%s), cpu 폴백", str(e)
        )
        fallback_compute = "float32" if compute_type == "float16" else compute_type
        model = WhisperModel(
            model_size, device="cpu", compute_type=fallback_compute, num_workers=2
        )
        logger.info("Whisper 모델 cpu로 폴백 로드됨")
        return model


def _has_audio_stream(video_path: str) -> bool:
    """
    ffmpeg를 사용하여 영상에 오디오 스트림이 있는지 확인합니다.

    Parameters
    ----------
    video_path : 영상 파일 경로

    Returns
    -------
    bool : 오디오 스트림이 있으면 True, 없으면 False
    """
    import subprocess

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "a",
                "-show_entries", "stream=codec_type",
                "-of", "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
        )

        # 오디오 스트림이 있으면 stdout에 "audio"가 포함됨
        output = result.stdout.decode("utf-8").strip()
        has_audio = "audio" in output
        logger.info(
            "오디오 스트림 확인 — 영상=%s, 결과=%s",
            video_path,
            "존재" if has_audio else "없음",
        )
        return has_audio
    except subprocess.TimeoutExpired:
        logger.warning("ffprobe 오디오 확인 타임아웃: %s", video_path)
        return True  # 타임아웃 시 안전하게 True 반환 (정상 처리 시도)
    except Exception as e:
        logger.error("ffprobe 오디오 확인 실패: %s, 오류: %s", video_path, str(e))
        raise


def _extract_audio_with_ffmpeg(video_path: str) -> str:
    """
    ffmpeg를 사용하여 영상에서 오디오를 WAV 형식으로 추출합니다.

    Parameters
    ----------
    video_path : 영상 파일 경로

    Returns
    -------
    str : 추출된 임시 WAV 파일 경로
    """
    import subprocess

    # 임시 WAV 파일 생성
    temp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    temp_audio.close()

    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-i",
                video_path,
                "-vn",  # 비디오 스트림 제거
                "-acodec", "pcm_s16le",  # 16비트 PCM
                "-ar", "16000",  # 샘플링 레이트 16kHz
                "-y",
                temp_audio.name,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        if result.returncode != 0:
            logger.error(
                "ffmpeg 오디오 추출 실패: %s", result.stderr.decode("utf-8")
            )
            os.remove(temp_audio.name)
            raise RuntimeError(f"ffmpeg 오디오 추출 실패: {result.stderr.decode('utf-8')}")

        logger.info("오디오 추출 완료 — %s", temp_audio.name)
        return temp_audio.name

    except Exception:
        # 예외 발생 시 임시 파일 정리
        if os.path.exists(temp_audio.name):
            os.remove(temp_audio.name)
        raise


async def transcribe_video(
    video_path: str,
    model_size: str = "small",
    device: str = "cuda",  # GPU 사용
    compute_type: str = "float16",
    on_progress: callable = None,  # 진행률 콜백 (stage, progress, message)
) -> WhisperResult:
    """
    영상 파일을 음성 인식하여 텍스트 + 시간대 세그먼트를 반환합니다.

    Parameters
    ----------
    video_path : 인식할 영상 파일 경로
    model_size : Whisper 모델 크기 (기본값: medium)
    device : 연산 장치 (기본값: cuda, 실패 시 cpu 폴백)
    compute_type : 연산 정밀도 (기본값: float16)
    on_progress : 진행률 콜백 함수 (stage, progress, message) — 선택적

    Returns
    -------
    WhisperResult :
        segments — [{text, start, end}, ...]
        detected_language — 감지된 언어 코드
    """
    # 파일 존재 확인
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video_path}")

    # 오디오 스트림 존재 여부 확인 (사전 검사)
    if not _has_audio_stream(video_path):
        raise NoAudioTrackError(
            f"[{os.path.basename(video_path)}] 이 영상에는 오디오 트랙이 없습니다."
        )

    logger.info("음성 인식 시작 — 영상=%s, 모델=%s", video_path, model_size)

    # 메모리 사용량: 시작 전
    mem_start = _get_memory_mb()
    logger.info("메모리 사용량 — 시작 전: %.1fMB", mem_start)

    # GPU 메모리: 인식 단계 시작
    gpu_prev = _log_gpu_memory("인식_시작")

    # 모델 로드 (GPU 우선, cpu 폴백)
    if on_progress:
        await on_progress("모델_로드", 5, "Whisper 모델 로딩 중...")
    model = _load_model(model_size, device, compute_type)
    gpu_prev = _log_gpu_memory("인식_모델_로드_후", gpu_prev)
    if on_progress:
        await on_progress("모델_로드", 15, "모델 로드 완료")

    # ffmpeg로 오디오 추출
    if on_progress:
        await on_progress("오디오_추출", 20, "오디오 추출 중...")
    audio_path = _extract_audio_with_ffmpeg(video_path)
    gpu_prev = _log_gpu_memory("인식_오디오_추출_후", gpu_prev)
    if on_progress:
        await on_progress("오디오_추출", 35, "오디오 추출 완료")

    try:
        # 음성 인식 실행 — 자동 언어 감지 활성화
        if on_progress:
            await on_progress("인식_진행", 40, "음성 인식 중...")
        segments_info, info = model.transcribe(
            audio_path,
            beam_size=5,
            language=None,  # None이면 자동 언어 감지
            vad_filter=True,  # VAD 활성화 — 배경 소음 제거로 인식 정확도 향상
            vad_parameters=VadOptions(
                threshold=0.3,
                min_silence_duration_ms=500,
            ),
        )
        if on_progress:
            await on_progress("인식_완료", 65, "음성 인식 완료")

        # GPU 메모리: 음성 인식 후 (피크)
        gpu_prev = _log_gpu_memory("인식_완료_피크", gpu_prev)

        # 메모리 사용량: 음성 인식 후 (피크)
        mem_after_transcribe = _get_memory_mb()
        logger.info(
            "메모리 사용량 — 시작 전: %.1fMB, 인식 후(피크): %.1fMB",
            mem_start,
            mem_after_transcribe,
        )

        detected_language = info.language if info.language else "unknown"
        logger.info(
            "감지된 언어: %s (신뢰도 %.2f)",
            detected_language,
            info.language_probability,
        )

        # 세그먼트 정리
        segments = []
        for seg in segments_info:
            segments.append(
                {
                    "text": seg.text.strip(),
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                }
            )

        logger.info(
            "음성 인식 완료 — 세그먼트 수=%d, 언어=%s",
            len(segments),
            detected_language,
        )

        return WhisperResult(
            segments=segments,
            detected_language=detected_language,
        )

    finally:
        # 임시 오디오 파일 정리
        if os.path.exists(audio_path):
            os.remove(audio_path)
            logger.debug("임시 오디오 파일 삭제: %s", audio_path)

        # 메모리 사용량: 최종 (정리 후)
        mem_final = _get_memory_mb()
        logger.info(
            "메모리 사용량 — 시작 전: %.1fMB, 인식 후(피크): %.1fMB, 정리 후: %.1fMB",
            mem_start,
            mem_after_transcribe,
            mem_final,
        )

        # GPU 메모리: 정리 후 (반환 확인)
        _log_gpu_memory("인식_정리_후", gpu_prev)


async def transcribe_batch(
    video_paths: List[str],
    model_size: str = "small",
    device: str = "cuda",
    compute_type: str = "float16",
) -> Dict[str, WhisperResult]:
    """
    여러 영상 파일을 일괄 음성 인식합니다.

    Parameters
    ----------
    video_paths : 인식할 영상 파일 경로 목록
    model_size : Whisper 모델 크기 (기본값: medium)
    device : 연산 장치 (기본값: cuda)
    compute_type : 연산 정밀도 (기본값: float16)

    Returns
    -------
    dict : {video_path: WhisperResult, ...}
    """
    results = {}

    # 모델 한 번 로드 후 재사용
    model = _load_model(model_size, device, compute_type)

    for video_path in video_paths:
        if not os.path.isfile(video_path):
            logger.warning("파일이 없어 건너뜀: %s", video_path)
            continue

        audio_path = _extract_audio_with_ffmpeg(video_path)

        try:
            segments_info, info = model.transcribe(
                audio_path,
                beam_size=5,
                language=None,
                vad_filter=True,  # VAD 활성화 — 배경 소음 제거로 인식 정확도 향상
                vad_parameters=VadOptions(
                    threshold=0.3,
                    min_silence_duration_ms=500,
                ),
            )

            detected_language = info.language if info.language else "unknown"
            segments = [
                {
                    "text": seg.text.strip(),
                    "start": round(seg.start, 2),
                    "end": round(seg.end, 2),
                }
                for seg in segments_info
            ]

            results[video_path] = WhisperResult(
                segments=segments,
                detected_language=detected_language,
            )
            logger.info("일괄 인식 완료 — %s (세그먼트=%d)", video_path, len(segments))

        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)

    return results
