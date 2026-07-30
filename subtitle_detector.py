import asyncio
import subprocess
import os
import shutil
import json
import base64
import logging
import tempfile
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None

try:
    import requests
except ImportError:
    requests = None


@dataclass
class SubtitleInfo:
    has_subtitle: bool          # 자막 존재 여부
    subtitle_type: str          # 'embedded' (내장), 'hardcoded' (번입), 'none'
    detected_language: str      # 감지된 언어 코드 ('en', 'ko' 등)
    text_lines: List[str]       # 추출된 원문 자막 텍스트
    time_ranges: List[Tuple[float, float]]  # 시간대 [(시작초, 종료초), ...]
    subtitle_region: Optional[Tuple[int, int, int, int]] = None  # 번입 자막 영역 (y0, y1, x0, x1)


def _run_ffmpeg(args: List[str]) -> Tuple[int, str, str]:
    """
    ffmpeg 명령어를 실행하고 (리턴코드, stdout, stderr)를 반환한다.

    Args:
        args: ffmpeg 인자 목록 ('ffmpeg' 제외)

    Returns:
        (returncode, stdout, stderr)
    """
    cmd = ["ffmpeg", "-y"] + args
    try:
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "ffmpeg 실행 시간 초과"


def _run_ffprobe(args: List[str]) -> Tuple[int, str, str]:
    """
    ffprobe 명령어를 실행하고 (리턴코드, stdout, stderr)를 반환한다.

    Args:
        args: ffprobe 인자 목록 ('ffprobe' 제외)

    Returns:
        (returncode, stdout, stderr)
    """
    cmd = ["ffprobe"] + args
    try:
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "ffprobe 실행 시간 초과"


def _probe_video(video_path: str) -> Dict:
    """
    ffmpeg probe를 사용하여 영상 메타데이터(JSON)를 반환한다.

    Args:
        video_path: 영상 파일 경로

    Returns:
        ffmpeg -v json -show_streams -show_format의 파싱된 JSON 딕셔너리
    """
    rc, stdout, stderr = _run_ffprobe([
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        video_path,
    ])
    if rc != 0:
        raise RuntimeError(f"ffprobe 실패: {stderr}")
    return json.loads(stdout)


def _get_video_duration(probe_data: Dict) -> float:
    """
    영상 재생 시간(초)을 반환한다.

    Args:
        probe_data: ffmpeg probe JSON 데이터

    Returns:
        영상 길이(초), 실패 시 0.0
    """
    try:
        return float(probe_data["format"]["duration"])
    except (KeyError, ValueError):
        for stream in probe_data.get("streams", []):
            if stream.get("codec_type") == "video":
                try:
                    return float(stream["duration"])
                except (KeyError, ValueError):
                    pass
        return 0.0


def _get_video_resolution(probe_data: Dict) -> Tuple[int, int]:
    """
    영상 해상도(너비, 높이)를 반환한다.

    Args:
        probe_data: ffmpeg probe JSON 데이터

    Returns:
        (width, height), 실패 시 (1920, 1080)
    """
    for stream in probe_data.get("streams", []):
        if stream.get("codec_type") == "video":
            width = int(stream.get("width", 1920))
            height = int(stream.get("height", 1080))
            return (width, height)
    return (1920, 1080)


def _find_subtitle_streams(probe_data: Dict) -> List[Dict]:
    """
    영상에서 내장 자막 스트림 목록을 반환한다.

    Args:
        probe_data: ffmpeg probe JSON 데이터

    Returns:
        자막 스트림 정보 딕셔너리 목록
    """
    subtitle_streams = []
    for stream in probe_data.get("streams", []):
        if stream.get("codec_type") == "subtitle":
            subtitle_streams.append(stream)
    return subtitle_streams


def _extract_embedded_subtitle(
    video_path: str,
    stream_index: int = 0,
) -> Tuple[List[str], List[Tuple[float, float]]]:
    """
    내장 자막 스트림을 .srt 파일로 추출한 후 텍스트와 시간대를 반환한다.

    Args:
        video_path: 영상 파일 경로
        stream_index: 추출할 자막 스트림 인덱스 (기본값: 0)

    Returns:
        (자막 텍스트 줄 목록, 시간대 목록 [(시작초, 종료초), ...])
    """
    with tempfile.NamedTemporaryFile(suffix=".srt", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        # ffmpeg로 자막 스트림을 .srt로 추출
        rc, stdout, stderr = _run_ffmpeg([
            "-i", video_path,
            "-map", f"0:s:{stream_index}",
            "-c:s", "srt",
            tmp_path,
        ])

        if rc != 0:
            # srt 코덱으로 변환 실패 시 텍스트 직접 추출 시도
            rc2, stdout2, stderr2 = _run_ffmpeg([
                "-i", video_path,
                "-map", f"0:s:{stream_index}",
                tmp_path,
            ])
            if rc2 != 0:
                return [], []

        # .srt 파일 파싱
        text_lines, time_ranges = _parse_srt(tmp_path)
        return text_lines, time_ranges
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _parse_srt(srt_path: str) -> Tuple[List[str], List[Tuple[float, float]]]:
    """
    .srt 파일을 파싱하여 자막 텍스트와 시간대를 추출한다.

    Args:
        srt_path: .srt 파일 경로

    Returns:
        (자막 텍스트 줄 목록, 시간대 목록 [(시작초, 종료초), ...])
    """
    text_lines = []
    time_ranges = []

    try:
        with open(srt_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    except Exception:
        return [], []

    # SRT 블록별 파싱
    blocks = content.strip().split("\n\n") if content.strip() else []

    for block in blocks:
        lines = block.strip().split("\n")
        if len(lines) < 2:
            continue

        # 첫 줄: 시퀀스 번호
        # 두 번째 줄: 시간대 (00:00:01,000 --> 00:00:04,000)
        time_line = lines[1].strip()
        if "-->" not in time_line:
            continue

        # 시간대 파싱
        try:
            times = time_line.split("-->")
            start_time = _parse_srt_timestamp(times[0].strip())
            end_time = _parse_srt_timestamp(times[1].strip())
            time_ranges.append((start_time, end_time))
        except (IndexError, ValueError):
            continue

        # 세 번째 줄 이후: 자막 텍스트
        subtitle_text = " ".join(lines[2:]).strip()
        if subtitle_text:
            text_lines.append(subtitle_text)

    return text_lines, time_ranges


def _parse_srt_timestamp(timestamp: str) -> float:
    """
    SRT 시간대 문자열을 초(浮動小数点)로 변환한다.

    Args:
        timestamp: '00:00:01,000' 형식의 시간대 문자열

    Returns:
        초 단위 부동소수점 값
    """
    # '00:00:01,000' → 1.0
    time_part, ms = timestamp.split(",")
    h, m, s = time_part.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _detect_language_from_text(text_lines: List[str]) -> str:
    """
    자막 텍스트를 기반으로 언어 코드를 추정한다.

    단순 유니코드 범위 기반 감지:
    - 한글 (Hangul): U+AC00 ~ U+D7A3, U+1100 ~ U+11FF, U+3130 ~ U+318F
    - 영문 (Latin): 기본 라틴 문자
    - 한자 (CJK): U+4E00 ~ U+9FFF
    - 일본어 (Hiragana/Katakana): U+3040 ~ U+30FF

    Args:
        text_lines: 자막 텍스트 줄 목록

    Returns:
        언어 코드 ('ko', 'en', 'ja', 'zh' 등)
    """
    if not text_lines:
        return "unknown"

    combined_text = " ".join(text_lines)

    # 각 언어별 문자 카운트
    ko_count = 0
    en_count = 0
    ja_hira_kata_count = 0
    zh_count = 0
    other_count = 0

    for char in combined_text:
        code = ord(char)
        if 0xAC00 <= code <= 0xD7A3 or 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:
            ko_count += 1
        elif 0x4E00 <= code <= 0x9FFF:
            zh_count += 1
        elif 0x3040 <= code <= 0x30FF:
            ja_hira_kata_count += 1
        elif 0x0041 <= code <= 0x007A or 0x0061 <= code <= 0x007A:
            en_count += 1
        else:
            other_count += 1

    # 가장 많은 문자를 가진 언어 반환
    counts = {
        "ko": ko_count,
        "en": en_count,
        "ja": ja_hira_kata_count,
        "zh": zh_count,
    }
    detected_lang = max(counts, key=counts.get)
    return detected_lang if counts[detected_lang] > 0 else "unknown"


def _detect_language_from_stream(stream: Dict) -> str:
    """
    자막 스트림 메타데이터에서 언어 코드를 추출한다.

    Args:
        stream: ffmpeg probe의 스트림 정보 딕셔너리

    Returns:
        언어 코드 ('en', 'ko' 등), 실패 시 'unknown'
    """
    # tags.lang 확인
    tags = stream.get("tags", {})
    if isinstance(tags, dict):
        lang = tags.get("language", "")
        if lang:
            return lang[:2].lower()

    # codec_tag 또는 다른 필드에서 언어 정보 추출 시도
    codec_name = stream.get("codec_name", "")
    if codec_name in ("subrip", "mov_text", "ssa", "ass"):
        return "unknown"

    return "unknown"


def _sample_frames_for_ocr(
    video_path: str,
    duration: float,
    resolution: Tuple[int, int],
    num_samples: int = 10,
) -> List[str]:
    """
    영상에서 균등하게 프레임 샘플링하여 임시 이미지 파일 경로를 반환한다.

    Args:
        video_path: 영상 파일 경로
        duration: 영상 길이(초)
        resolution: (너비, 높이)
        num_samples: 샘플링할 프레임 수

    Returns:
        임시 이미지 파일 경로 목록
    """
    temp_files = []

    # 영상 길이에 따라 샘플링 간격 계산
    if duration <= 0:
        return temp_files

    # 시작 2초부터 끝 1초 전까지 균등 샘플링 (시작/끝 로고 제외)
    start_offset = min(2.0, duration * 0.05)
    end_offset = max(duration - 1.0, duration * 0.95)

    if end_offset <= start_offset:
        return temp_files

    interval = (end_offset - start_offset) / max(num_samples - 1, 1)

    for i in range(num_samples):
        timestamp = start_offset + interval * i
        tmp_file = tempfile.NamedTemporaryFile(
            suffix=".jpg", delete=False
        )
        temp_files.append(tmp_file.name)
        tmp_file.close()

        # ffmpeg로 특정 시간대 프레임 추출
        _run_ffmpeg([
            "-ss", f"{timestamp:.2f}",
            "-i", video_path,
            "-vframes", "1",
            "-q:v", "2",
            tmp_file.name,
        ])

    return temp_files


def _ocr_subtitle_region(
    image_paths: List[str],
    resolution: Tuple[int, int],
) -> Tuple[List[str], List[Tuple[float, float]], Optional[Tuple[int, int, int, int]]]:
    """
    RapidOCR을 사용하여 영상 하단 영역에서 번입 자막을 감지한다.

    Args:
        image_paths: OCR 처리할 이미지 파일 경로 목록
        resolution: 영상 해상도 (너비, 높이)

    Returns:
        (감지된 자막 텍스트 목록, 빈 시간대 목록, 자막 영역 좌표 (y0, y1, x0, x1))
    """
    if RapidOCR is None:
        return [], [], None

    try:
        ocr = RapidOCR()
    except Exception:
        return [], [], None

    width, height = resolution
    # 번입 자막은 일반적으로 영상 하단 15~20% 영역에 위치
    roi_y_start = int(height * 0.75)
    roi_y_end = int(height * 0.95)

    detected_texts = []
    subtitle_boxes: List[List] = []

    for img_path in image_paths:
        try:
            result, elapse_time = ocr(img_path, cls=True, det=True, rec=True)
            if result is None:
                continue

            for box, text, confidence in result:
                # 바운딩 박스 좌표: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                y_coords = [box[i][1] for i in range(4)]
                avg_y = sum(y_coords) / 4.0

                # 하단 ROI 영역 내에 있는 텍스트만 자막으로 간주
                if roi_y_start <= avg_y <= roi_y_end:
                    # 신뢰도 20% 이상인 텍스트만 채택 (매우 낮은 해상도에서도 자막 인식 가능)
                    if confidence >= 0.2:
                        detected_texts.append(text.strip())
                        subtitle_boxes.append(box)
        except Exception:
            continue
        finally:
            # 임시 파일 정리
            if os.path.exists(img_path):
                os.remove(img_path)

    # 자막 영역 좌표 계산 (모든 감지된 박스를 아우르는 통합 영역)
    subtitle_region = None
    if subtitle_boxes:
        all_y0 = min(box[j][1] for box in subtitle_boxes for j in range(4))
        all_y1 = max(box[j][1] for box in subtitle_boxes for j in range(4))
        all_x0 = min(box[j][0] for box in subtitle_boxes for j in range(4))
        all_x1 = max(box[j][0] for box in subtitle_boxes for j in range(4))

        # 여백 추가 (자막 주변 영역 포함)
        padding_y = int((all_y1 - all_y0) * 0.3)
        padding_x = int((all_x1 - all_x0) * 0.1)

        y0 = int(max(0, all_y0 - padding_y))
        y1 = int(min(height, all_y1 + padding_y))
        x0 = int(max(0, all_x0 - padding_x))
        x1 = int(min(width, all_x1 + padding_x))

        subtitle_region = (y0, y1, x0, x1)

    return detected_texts, [], subtitle_region


async def detect_subtitles(
    video_path: str,
    vision_model: str | None = None,
    on_progress: Optional[callable] = None,
) -> SubtitleInfo:
    """
    영상에서 자막을 감지한다.

    감지 순서:
    1. ffmpeg로 내장 자막 트랙 확인
    2. 내장 트랙이 있으면 .srt 추출 후 텍스트 + 시간대 반환
    3. 내장 트랙 없으면 LM Studio 비전 모델로 자막 존재 여부 사전 감지
    4. RapidOCR으로 번입 자막 감지 (비전 결과와 비교하여 신뢰도 향상)
    5. 둘 다 없으면 'none' 반환

    Args:
        video_path: 영상 파일 경로
        vision_model: 비전 모델 이름 (None이면 기본값 사용)
        on_progress: 진행률 콜백 함수 (stage, progress, message) — SSE 푸시용

    Returns:
        SubtitleInfo 인스턴스

    Raises:
        FileNotFoundError: 영상 파일이 존재하지 않을 경우
        RuntimeError: ffmpeg 처리 중 오류가 발생한 경우
    """
    # 입력 파일 확인
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video_path}")

    def _progress(stage: str, progress: int, message: str):
        if on_progress:
            on_progress(stage, progress, message)

    # 1. ffmpeg probe로 메타데이터 획득
    _progress("detecting", 5, "스트림 자막 확인 중...")
    probe_data = _probe_video(video_path)
    duration = _get_video_duration(probe_data)
    resolution = _get_video_resolution(probe_data)
    logger.info("영상 분석 시작: %s (해상도=%sx%s, 길이=%.1f초)",
                video_path, resolution[0], resolution[1], duration)

    # 2. 내장 자막 스트림 확인
    subtitle_streams = _find_subtitle_streams(probe_data)

    if subtitle_streams:
        # 내장 자막이 있는 경우
        logger.info("내장 자막 스트림 감지: %d개", len(subtitle_streams))
        stream = subtitle_streams[0]
        detected_lang = _detect_language_from_stream(stream)

        text_lines, time_ranges = _extract_embedded_subtitle(video_path, 0)

        # 텍스트 기반 언어 감지로 보완 (스트림 메타데이터가 없을 때)
        if detected_lang == "unknown" and text_lines:
            detected_lang = _detect_language_from_text(text_lines)

        return SubtitleInfo(
            has_subtitle=True,
            subtitle_type="embedded",
            detected_language=detected_lang,
            text_lines=text_lines,
            time_ranges=time_ranges,
        )

    # 3. 내장 자막 없음 → LM Studio 비전 모델로 사전 감지 (비동기 블로킹 방지)
    logger.info("내장 자막 없음, 비전 모델로 사전 감지 수행")
    _progress("detecting", 7, "비전 감지 중...")
    vision_result = await asyncio.to_thread(
        _vision_detect_subtitle, video_path,
        **({"vision_model": vision_model} if vision_model else {}),
    )
    logger.info("비전 모델 결과: has_subtitle=%s, language=%s, confidence=%.2f",
                vision_result.get("has_subtitle", False),
                vision_result.get("language", "unknown"),
                vision_result.get("confidence", 0.0))

    # 4. RapidOCR으로 번입 자막 감지
    logger.info("OCR 프레임 샘플링 시작...")
    _progress("detecting", 8, "OCR 처리 중...")
    frame_paths = _sample_frames_for_ocr(video_path, duration, resolution)
    logger.info("OCR 프레임 샘플링 완료: %d개 프레임", len(frame_paths))

    if not frame_paths:
        # 프레임 추출 실패 시 비전 결과 참조
        if vision_result.get("has_subtitle", False):
            return SubtitleInfo(
                has_subtitle=True,
                subtitle_type="hardcoded",
                detected_language=vision_result.get("language", "unknown"),
                text_lines=[],
                time_ranges=[],
            )
        return SubtitleInfo(
            has_subtitle=False,
            subtitle_type="none",
            detected_language="unknown",
            text_lines=[],
            time_ranges=[],
        )

    ocr_texts, _, ocr_region = await asyncio.to_thread(
        _ocr_subtitle_region, frame_paths, resolution,
    )
    logger.info("OCR 자막 감지 결과: %d개 텍스트 추출", len(ocr_texts))
    if ocr_texts:
        logger.info("OCR 추출 텍스트 샘플: %s", ocr_texts[:5])
    else:
        logger.info("OCR에서 텍스트를 추출하지 못했습니다")

    # 비전 결과와 OCR 결과를 비교하여 신뢰도 향상
    vision_has_sub = vision_result.get("has_subtitle", False)
    vision_lang = vision_result.get("language", "unknown")

    if ocr_texts:
        # 번입 자막 감지 성공
        detected_lang = _detect_language_from_text(ocr_texts)

        # 비전 결과와 언어가 다르면 비전 결과를 우선 (비전 모델이 더 정확한 언어 판단 가능)
        if vision_has_sub and vision_lang != "unknown":
            detected_lang = vision_lang

        # 중복 텍스트 제거 (순서 유지)
        unique_texts = list(dict.fromkeys(ocr_texts))

        return SubtitleInfo(
            has_subtitle=True,
            subtitle_type="hardcoded",
            detected_language=detected_lang,
            text_lines=unique_texts,
            time_ranges=[],  # 번입 자막은 시간대 정보 없음
            subtitle_region=ocr_region,
        )

    # OCR에서 텍스트를 추출했지만 3개 이상이면 비전 결과와 무관하게 자막 존재로 판단
    if ocr_texts and len(ocr_texts) >= 3:
        detected_lang = _detect_language_from_text(ocr_texts)
        unique_texts = list(dict.fromkeys(ocr_texts))
        return SubtitleInfo(
            has_subtitle=True,
            subtitle_type="hardcoded",
            detected_language=detected_lang,
            text_lines=unique_texts,
            time_ranges=[],
            subtitle_region=ocr_region,
        )

    # OCR 실패 시 비전 결과로 폴백
    if vision_has_sub:
        return SubtitleInfo(
            has_subtitle=True,
            subtitle_type="hardcoded",
            detected_language=vision_lang,
            text_lines=[],
            time_ranges=[],
        )

    # 5. 자막 없음
    logger.info("자막 감지 실패: subtitle_type=none")
    return SubtitleInfo(
        has_subtitle=False,
        subtitle_type="none",
        detected_language="unknown",
        text_lines=[],
        time_ranges=[],
    )


def _vision_detect_subtitle(
    video_path: str,
    lm_studio_url: str = "http://100.106.32.126:1234",
    vision_model: Optional[str] = None,
    num_frames: int = 5,
) -> dict:
    """
    LM Studio 비전 모델을 사용하여 영상에서 자막 존재 여부를 감지한다.

    단계:
    1. ffmpeg로 영상에서 균등하게 샘플 프레임 추출 (PNG)
    2. 각 프레임을 base64로 인코딩
    3. LM Studio /v1/chat/completions에 이미지 + 프롬프트 전송
    4. 응답 파싱 — 자막 존재 여부 + 언어 추출

    Args:
        video_path: 영상 파일 경로
        lm_studio_url: LM Studio 서버 주소
        vision_model: 사용할 비전 모델 이름
        num_frames: 분석할 프레임 수

    Returns:
        {
            "has_subtitle": True/False,
            "language": "ko"/"en"/"ja"/etc,
            "is_korean": True/False,
            "confidence": 0.0~1.0,
            "frames_analyzed": int
        }
    """
    if requests is None:
        return {
            "has_subtitle": False,
            "language": "unknown",
            "is_korean": False,
            "confidence": 0.0,
            "frames_analyzed": 0,
            "error": "requests 모듈이 설치되어 있지 않습니다",
        }

    # vision_model이 None이면 LM Studio에서 첫 번째 사용 가능한 모델 조회
    if vision_model is None:
        try:
            resp = requests.get(f"{lm_studio_url}/v1/models", timeout=10)
            if resp.status_code == 200:
                models_data = resp.json()
                model_list = models_data.get("data", [])
                if model_list:
                    vision_model = model_list[0].get("id")
        except Exception:
            pass
        if not vision_model:
            return {
                "has_subtitle": False,
                "language": "unknown",
                "is_korean": False,
                "confidence": 0.0,
                "frames_analyzed": 0,
                "error": "사용 가능한 비전 모델을 찾을 수 없습니다",
            }

    # 단계 1: ffmpeg로 샘플 프레임 추출 (PNG)
    temp_dir = tempfile.mkdtemp(prefix="vision_sub_")
    frame_pattern = os.path.join(temp_dir, "frame_%03d.png")
    frame_paths = []

    try:
        rc, stdout, stderr = _run_ffmpeg([
            "-i", video_path,
            "-vf",
            f"fps=1,scale=-1:480,tile={num_frames}x1,scale=iw*{num_frames}:ih",
            "-frames:v", str(num_frames),
            frame_pattern,
        ])

        # 추출된 프레임 파일 목록 수집
        for i in range(num_frames):
            fpath = os.path.join(temp_dir, f"frame_{i:03d}.png")
            if os.path.exists(fpath):
                frame_paths.append(fpath)

        if not frame_paths:
            return {
                "has_subtitle": False,
                "language": "unknown",
                "is_korean": False,
                "confidence": 0.0,
                "frames_analyzed": 0,
                "error": "프레임 추출 실패",
            }

        # 단계 2 & 3: 각 프레임에 대해 비전 API 호출
        prompt = (
            "화면 하단에 자막이 있는가? 있다면 어떤 언어인지 알려줘. "
            "한국어인지도 판단해 줘. "
            "JSON 형식으로만 응답해 줘: "
            "{\"has_subtitle\": true/false, \"language\": 'ko'/'en'/'ja'/'zh'/etc}"
        )

        results = []
        frames_analyzed = 0

        for frame_path in frame_paths:
            try:
                # base64 인코딩
                with open(frame_path, "rb") as f:
                    img_base64 = base64.b64encode(f.read()).decode()

                # LM Studio 비전 API 호출
                response = requests.post(
                    f"{lm_studio_url}/v1/chat/completions",
                    json={
                        "model": vision_model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": f"data:image/png;base64,{img_base64}"
                                        },
                                    },
                                    {"type": "text", "text": prompt},
                                ],
                            }
                        ],
                        "max_tokens": 200,
                    },
                    timeout=60,
                )

                if response.status_code == 200:
                    data = response.json()
                    content = (
                        data["choices"][0]["message"].get("content")
                        or data["choices"][0]["message"].get("text", "")
                    )

                    # JSON 파싱 시도
                    try:
                        parsed = json.loads(content)
                        has_sub = parsed.get("has_subtitle", False)
                        lang = parsed.get("language", "unknown")
                        results.append({
                            "has_subtitle": bool(has_sub),
                            "language": str(lang).lower(),
                        })
                    except (json.JSONDecodeError, KeyError):
                        # JSON 파싱 실패 시 텍스트에서 키워드 추출
                        content_lower = content.lower()
                        has_sub = "true" in content_lower or "자막" in content
                        lang = "unknown"
                        for l in ["ko", "en", "ja", "zh"]:
                            if f'"{l}"' in content_lower or f"'{l}'" in content_lower:
                                lang = l
                                break
                        results.append({
                            "has_subtitle": bool(has_sub),
                            "language": lang,
                        })

                    frames_analyzed += 1

            except Exception:
                # 개별 프레임 처리 실패 시 다음 프레임으로 진행
                continue

        if not results:
            return {
                "has_subtitle": False,
                "language": "unknown",
                "is_korean": False,
                "confidence": 0.0,
                "frames_analyzed": frames_analyzed,
                "error": "비전 API 응답 파싱 실패",
            }

        # 단계 4: 다수결로 최종 결과 결정 (민감도 향상: 5개 중 2개 이상이면 자막 존재로 판단)
        subtitle_count = sum(1 for r in results if r["has_subtitle"])
        has_subtitle = subtitle_count >= 2

        # 언어는 자막이 감지된 프레임 중 가장 많은 언어 채택
        lang_counts: Dict[str, int] = {}
        for r in results:
            if r["has_subtitle"]:
                lang = r["language"]
                lang_counts[lang] = lang_counts.get(lang, 0) + 1

        detected_language = max(lang_counts, key=lang_counts.get) if lang_counts else "unknown"
        confidence = subtitle_count / len(results) if results else 0.0

        return {
            "has_subtitle": has_subtitle,
            "language": detected_language,
            "is_korean": detected_language == "ko",
            "confidence": round(confidence, 2),
            "frames_analyzed": frames_analyzed,
        }

    finally:
        # 임시 디렉토리 정리
        shutil.rmtree(temp_dir, ignore_errors=True)


