import asyncio
import subprocess
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional, Tuple
from dataclasses import dataclass

try:
    from simple_lama_inpainting import SimpleLama
    import torch
    _lama_device = "cuda" if torch.cuda.is_available() else "cpu"
    inpaint_model = SimpleLama(device=torch.device(_lama_device))
except ImportError:
    inpaint_model = None
except Exception:
    inpaint_model = None

# LaMa 모델 스레드 안전성을 위한 락 (동시 접근 방지)
_inpaint_lock = threading.Lock()

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import numpy as np
except ImportError:
    np = None


@dataclass
class SubtitleRemovalResult:
    """
    번입 자막 제거 결과 정보.

    Attributes:
        success: 제거 작업 성공 여부
        output_path: 출력 영상 파일 경로 (성공 시)
        removed_region: 제거된 자막 영역 좌표 (y0, y1, x0, x1)
        frames_processed: 처리된 프레임 수
        error_message: 실패 시 오류 메시지
    """
    success: bool
    output_path: str = ""
    removed_region: Optional[Tuple[int, int, int, int]] = None  # (y0, y1, x0, x1)
    frames_processed: int = 0
    error_message: str = ""


def _run_ffmpeg(args: list, use_probe: bool = False) -> Tuple[int, str, str]:
    """
    ffmpeg(또는 ffprobe) 명령어를 실행하고 (리턴코드, stdout, stderr)를 반환한다.

    Args:
        args: 명령어 인자 목록
        use_probe: True일 경우 ffprobe 사용, False일 경우 ffmpeg 사용

    Returns:
        (returncode, stdout, stderr)
    """
    cmd = ["ffprobe" if use_probe else "ffmpeg"] + args
    try:
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "ffmpeg 실행 시간 초과"


def _get_video_info(video_path: str) -> Tuple[int, int, float, int]:
    """
    영상에서 해상도, 프레임률, 재생 시간, 총 프레임 수를 추출한다.

    Args:
        video_path: 영상 파일 경로

    Returns:
        (너비, 높이, fps, 총프레임수)
    """
    rc, stdout, stderr = _run_ffmpeg([
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        video_path,
    ], use_probe=True)

    if rc != 0:
        raise RuntimeError(f"ffprobe 실패: {stderr}")

    import json
    data = json.loads(stdout)

    width = 1920
    height = 1080
    fps = 30.0
    total_frames = 0

    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            width = int(stream.get("width", width))
            height = int(stream.get("height", height))
            # 프레임률 파싱 ("30/1" 같은 분수 형태 처리)
            r_frame_rate = stream.get("r_frame_rate", "30/1")
            if "/" in str(r_frame_rate):
                num, den = r_frame_rate.split("/")
                fps = float(num) / float(den) if float(den) != 0 else 30.0
            else:
                fps = float(r_frame_rate)
            total_frames = int(stream.get("nb_read_frames", 0))

    # 총 프레임이 0이면 재생 시간에서 계산
    if total_frames == 0:
        duration = float(data.get("format", {}).get("duration", 0))
        total_frames = int(duration * fps)

    return width, height, fps, total_frames


def _extract_all_frames(
    video_path: str,
    output_dir: str,
) -> list:
    """
    영상에서 모든 프레임을 PNG 이미지로 추출한다.

    Args:
        video_path: 영상 파일 경로
        output_dir: 프레임 저장 디렉토리

    Returns:
        정렬된 프레임 파일 경로 목록
    """
    _run_ffmpeg([
        "-i", video_path,
        "-vf", "format=rgb24",
        os.path.join(output_dir, "%06d.png"),
    ])

    # 정렬된 프레임 파일 목록 반환
    frames = sorted([
        os.path.join(output_dir, f)
        for f in os.listdir(output_dir)
        if f.endswith(".png")
    ])
    return frames


def _create_subtitle_mask(
    height: int,
    width: int,
    subtitle_region: Tuple[int, int, int, int],
) -> "np.ndarray":
    """
    자막 영역에 해당하는 이진 마스크를 생성한다.

    Args:
        height: 영상 높이
        width: 영상 너비
        subtitle_region: (y0, y1, x0, x1) 픽셀 좌표

    Returns:
        이진 마스크 numpy 배열 (자막 영역=255, 배경=0)
    """
    if np is None:
        raise RuntimeError("numpy 패키지가 설치되어 있지 않습니다")

    y0, y1, x0, x1 = subtitle_region
    # 경계값 보정
    y0 = max(0, min(y0, height))
    y1 = max(0, min(y1, height))
    x0 = max(0, min(x0, width))
    x1 = max(0, min(x1, width))

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return mask


def _detect_subtitle_region_auto(
    video_path: str,
    resolution: Tuple[int, int],
) -> Optional[Tuple[int, int, int, int]]:
    """
    RapidOCR을 사용하여 영상에서 번입 자막 영역을 자동 감지한다.

    Args:
        video_path: 영상 파일 경로
        resolution: (너비, 높이)

    Returns:
        자막 영역 좌표 (y0, y1, x0, x1), 감지 실패 시 None
    """
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None

    width, height = resolution

    # 하단 ROI 영역 정의 (자막이 일반적으로 위치하는 범위)
    roi_y_start = int(height * 0.70)
    roi_y_end = int(height * 0.95)

    try:
        ocr = RapidOCR()
    except Exception:
        return None

    # 영상 길이에 따라 샘플링 프레임 수 결정
    _, _, fps, total_frames = _get_video_info(video_path)
    sample_count = min(15, max(5, total_frames // 200))

    if sample_count < 3:
        sample_count = 3

    # 균등 샘플링 시간대 계산
    duration = total_frames / fps if fps > 0 else 60.0
    start_offset = min(2.0, duration * 0.05)
    end_offset = max(duration - 1.0, duration * 0.95)

    if end_offset <= start_offset:
        return None

    interval = (end_offset - start_offset) / max(sample_count - 1, 1)

    # 자막 영역 좌표 수집
    subtitle_boxes = []

    for i in range(sample_count):
        timestamp = start_offset + interval * i

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # ffmpeg로 프레임 추출
            _run_ffmpeg([
                "-ss", f"{timestamp:.2f}",
                "-i", video_path,
                "-vframes", "1",
                "-q:v", "2",
                tmp_path,
            ])

            # OCR 실행
            result, _ = ocr(tmp_path, cls=True, det=True, rec=True)
            if result is None:
                continue

            for box, text, confidence in result:
                y_coords = [box[j][1] for j in range(4)]
                avg_y = sum(y_coords) / 4.0

                # 하단 ROI 영역 + 신뢰도 20% 이상 (낮은 해상도에서도 자막 인식 가능)
                if roi_y_start <= avg_y <= roi_y_end and confidence >= 0.2:
                    subtitle_boxes.append(box)
        except Exception:
            continue
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # 자막 감지되지 않으면 None 반환
    if not subtitle_boxes:
        return None

    # 모든 감지된 박스를 아우르는 통합 영역 계산
    all_y0 = min(box[j][1] for box in subtitle_boxes for j in range(4))
    all_y1 = max(box[j][1] for box in subtitle_boxes for j in range(4))
    all_x0 = min(box[j][0] for box in subtitle_boxes for j in range(4))
    all_x1 = max(box[j][0] for box in subtitle_boxes for j in range(4))

    # 여백 추가 (자막 주변 영역 포함) — Y축 15%, X축 5%로 축소
    padding_y = int((all_y1 - all_y0) * 0.15)
    padding_x = int((all_x1 - all_x0) * 0.05)

    y0 = max(0, all_y0 - padding_y)
    y1 = min(height, all_y1 + padding_y)
    x0 = max(0, all_x0 - padding_x)
    x1 = min(width, all_x1 + padding_x)

    # dilate 적용: 자막 경계 완전 포함 (5x5 커널)
    try:
        if np is not None:
            temp_mask = np.zeros((height, width), dtype=np.uint8)
            temp_mask[y0:y1, x0:x1] = 255
            dilated = cv2.dilate(temp_mask, np.ones((5, 5), np.uint8), iterations=1)
            coords = np.column_stack(np.where(dilated > 0))
            y0 = max(0, int(coords[:, 0].min()))
            y1 = min(height, int(coords[:, 0].max()) + 1)
            x0 = max(0, int(coords[:, 1].min()))
            x1 = min(width, int(coords[:, 1].max()) + 1)
    except Exception:
        pass

    return (y0, y1, x0, x1)


def _inpaint_frame(
    frame_path: str,
    mask_path: str,
    output_path: str,
) -> bool:
    """
    LaMa 모델을 사용하여 단일 프레임의 자막 영역을 inpainting 처리한다.
    실패 시 Gaussian blur 폴백을 사용한다.

    Args:
        frame_path: 입력 프레임 이미지 경로
        mask_path: 이진 마스크 파일 경로
        output_path: 출력 프레임 이미지 경로

    Returns:
        처리 성공 여부
    """
    if inpaint_model is None:
        return False

    try:
        # SimpleLama는 PIL.Image 또는 numpy.ndarray를 받음
        from PIL import Image
        image = Image.open(frame_path)
        mask_img = Image.open(mask_path)
        inpainted = inpaint_model(image, mask_img)

        if np is not None and cv2 is not None:
            # LaMa 결과에 feathering + 알파 블렌딩 적용 (경계 흐림 해결)
            original_frame = cv2.imread(frame_path)
            binary_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            # inpainted 결과를 numpy 배열로 변환
            if hasattr(inpainted, "convert"):
                inpainted_np = np.array(inpainted.convert("RGB"))
                inpainted_np = cv2.cvtColor(inpainted_np, cv2.COLOR_RGB2BGR)
            else:
                inpainted_np = inpainted

            # 마스크 feathering — Gaussian blur로 부드러운 경계 생성
            kernel_size = max(5, min(original_frame.shape[:2]) // 40)
            feathered_mask = cv2.GaussianBlur(
                binary_mask.astype(np.float32) / 255.0,
                (0, 0),
                kernel_size * 0.25,
            )

            # 알파 블렌딩 — LaMa 결과 신뢰도 증가 (alpha=0.95)
            alpha = 0.95
            blended = np.uint16(
                inpainted_np.astype(np.uint16) * feathered_mask[:, :, np.newaxis] * alpha
                + original_frame.astype(np.uint16) * (1 - feathered_mask[:, :, np.newaxis])
            )
            blended = np.clip(blended, 0, 255).astype(np.uint8)
            cv2.imwrite(output_path, blended)
        elif hasattr(inpainted, "save"):
            inpainted.save(output_path)
        return True
    except Exception as _lama_error:
        # GPU 메모리 정리 (OOM 방지)
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

        # 폴백: Gaussian blur로 자막 영역 처리
        try:
            if cv2 is not None and np is not None:
                frame = cv2.imread(frame_path)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                blurred = cv2.GaussianBlur(frame, (21, 21), 0)
                # 마스크 feathering - 부드러운 경계 생성
                kernel_size = max(5, min(frame.shape[:2]) // 40)
                feathered_mask = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), kernel_size * 0.25)
                # 알파 블렌딩 - 원본과 블러 결과를 부드럽게 혼합
                result = np.uint16(frame * (1 - feathered_mask[:, :, np.newaxis]) +
                                   blurred * feathered_mask[:, :, np.newaxis])
                result = np.clip(result, 0, 255).astype(np.uint8)
                cv2.imwrite(output_path, result)
            return True
        except Exception:
            return False


def _reassemble_video(
    frame_dir: str,
    output_path: str,
    fps: float,
    video_codec: str = "libx264",
    video_source: Optional[str] = None,
) -> bool:
    """
    처리된 프레임들을 ffmpeg로 영상으로 재조립한다.

    Args:
        frame_dir: 프레임 디렉토리 경로
        output_path: 출력 영상 파일 경로
        fps: 프레임률
        video_codec: 비디오 코덱 (기본값: libx264)
        video_source: 원본 영상 경로 (오디오 복사용, 선택 사항)

    Returns:
        재조립 성공 여부
    """
    # 출력 포맷에 따라 코덱 자동 선택
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".webm":
        video_codec = "libvpx-vp9"
    elif ext in (".mkv",):
        video_codec = "libx264"

    # ffmpeg 인자 구성
    ffmpeg_args = [
        "-r", f"{fps:.2f}",
        "-i",
        os.path.join(frame_dir, "%06d.png"),
    ]

    # 원본 영상이 제공되면 오디오 스트림도 포함
    if video_source is not None:
        ffmpeg_args.extend(["-i", video_source])

    ffmpeg_args.extend([
        "-c:v", video_codec,
        "-crf", "18",
        "-pix_fmt", "yuv420p",
    ])

    # 오디오가 있는 경우 복사 매핑 추가 (원본 자막 스트림 배제)
    if video_source is not None:
        ffmpeg_args.extend([
            "-map", "0:v",         # 프레임에서 비디오 스트림 매핑
            "-map", "1:a?",        # 원본 영상에서 오디오 스트림 매핑 (선택적)
            "-c:a", "copy",
        ])
    else:
        ffmpeg_args.extend(["-map", "0:v"])

    ffmpeg_args.extend([
        "-movflags", "+faststart",
        output_path,
    ])

    rc, stdout, stderr = _run_ffmpeg(ffmpeg_args)

    return rc == 0


async def remove_hardcoded_subtitles(
    video_path: str,
    output_path: str,
    subtitle_region: Optional[Tuple[int, int, int, int]] = None,  # (y0, y1, x0, x1) 픽셀 좌표
    on_progress: Optional[Callable[[int, str], None]] = None,  # (진행률 %, 메시지)
) -> SubtitleRemovalResult:
    """
    영상에서 번입 자막을 AI 기반 inpainting으로 제거한다.

    동작 방식:
    1. subtitle_region이 주어지면 해당 영역을 마스크로 사용
    2. 없으면 RapidOCR 자동 감지 후 마스크 생성
    3. 영상을 프레임별로 추출
    4. LaMa 모델로 각 프레임의 자막 영역 inpainting 처리 (GPU cuda)
    5. 처리된 프레임을 ffmpeg로 영상 재조립

    Args:
        video_path: 입력 영상 파일 경로
        output_path: 출력 영상 파일 경로
        subtitle_region: 자막 영역 좌표 (y0, y1, x0, x1),
                        None일 경우 자동 감지
        on_progress: 진행률 콜백 함수 (progress_percent, message)
                    프레임 처리마다 일정 간격으로 호출됨

    Returns:
        SubtitleRemovalResult 인스턴스

    Raises:
        FileNotFoundError: 입력 영상 파일이 존재하지 않을 경우
        RuntimeError: 처리 중 치명적 오류가 발생한 경우
    """
    # 입력 파일 확인
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video_path}")

    # 필수 패키지 확인
    if inpaint_model is None:
        return SubtitleRemovalResult(
            success=False,
            error_message="simple_lama_inpainting 패키지가 설치되어 있지 않거나 초기화 실패했습니다",
        )

    try:
        # 1. 영상 정보 추출 (GPU 집약 작업 → 별도 스레드)
        width, height, fps, total_frames = await asyncio.to_thread(
            _get_video_info, video_path
        )

        # 2. 자막 영역 결정 (지정 또는 자동 감지 — GPU 집약 작업 → 별도 스레드)
        if subtitle_region is None:
            subtitle_region = await asyncio.to_thread(
                _detect_subtitle_region_auto, video_path, (width, height)
            )
            if subtitle_region is None:
                return SubtitleRemovalResult(
                    success=False,
                    error_message="자동 자막 감지에 실패했습니다. subtitle_region을 직접 지정해주세요",
                )

        y0, y1, x0, x1 = subtitle_region

        # 3. 마스크 생성
        mask = _create_subtitle_mask(height, width, subtitle_region)

        # 임시 디렉토리 생성
        with tempfile.TemporaryDirectory() as temp_dir:
            frame_dir = os.path.join(temp_dir, "frames")
            masked_frame_dir = os.path.join(temp_dir, "masked_frames")
            mask_file = os.path.join(temp_dir, "mask.png")

            os.makedirs(frame_dir, exist_ok=True)
            os.makedirs(masked_frame_dir, exist_ok=True)

            # 마스크 파일 저장 (모든 프레임 동일)
            if cv2 is not None:
                cv2.imwrite(mask_file, mask)
            else:
                from PIL import Image
                img = Image.fromarray(mask)
                img.save(mask_file)

            # 4. 모든 프레임 추출 (GPU 집약 작업 → 별도 스레드)
            frames = await asyncio.to_thread(
                _extract_all_frames, video_path, frame_dir
            )

            if not frames:
                return SubtitleRemovalResult(
                    success=False,
                    error_message="프레임 추출에 실패했습니다",
                )

            # 5. 프레임별 inpainting 처리 (병렬 처리: ThreadPoolExecutor)
            processed_count = 0
            total_frames = len(frames)

            def _process_single_frame(idx_and_path):
                """단일 프레임 처리 함수 (스레드 풀에서 실행) — 락으로 스레드 안전성 확보"""
                idx, frame_path = idx_and_path
                frame_name = os.path.basename(frame_path)
                output_frame_path = os.path.join(masked_frame_dir, frame_name)

                try:
                    # LaMa 모델은 스레드 안전하지 않으므로 락으로 동시 접근 방지
                    with _inpaint_lock:
                        success = _inpaint_frame(frame_path, mask_file, output_frame_path)
                    if not success:
                        # inpainting 실패 시 원본 프레임 복사
                        import shutil
                        shutil.copy2(frame_path, output_frame_path)
                    return idx, True
                except Exception:
                    # 예외 발생 시 원본 프레임 복사
                    try:
                        import shutil
                        shutil.copy2(frame_path, output_frame_path)
                    except Exception:
                        pass
                    return idx, False

            # GPU VRAM 기반으로 max_workers 조정
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if vram_gb < 8:
                    max_workers = 2
                else:
                    max_workers = 4
            else:
                # CPU 환경에서는 CPU 코어 수 기반 설정
                max_workers = min(8, max(4, os.cpu_count() or 4))

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(_process_single_frame, (idx, frame_path))
                    for idx, frame_path in enumerate(frames)
                ]

                # 결과 수집 및 진행률 업데이트
                completed_count = 0
                last_progress_reported = 0
                for future in asyncio.as_completed(
                    [asyncio.wrap_future(future) for future in futures]
                ):
                    try:
                        idx, success = await future
                        if success:
                            processed_count += 1
                        completed_count += 1

                        # GPU 메모리 정리 + 진행률 업데이트 — 50프레임마다 (누수 방지 + SSE 푸시)
                        if completed_count - last_progress_reported >= 50 or completed_count == total_frames:
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                            # 진행률 콜백 호출 (inpainting 내부 진행률: 0~100%)
                            if on_progress is not None:
                                inner_progress = int(completed_count / total_frames * 100)
                                on_progress(inner_progress,
                                            f"자막 제거 처리 중 ({completed_count}/{total_frames} 프레임)")
                            last_progress_reported = completed_count
                    except Exception as e:
                        # 개별 프레임 처리 실패 시 무시하고 계속 진행
                        processed_count += 1
                        completed_count += 1

            # 6. 영상 재조립 (ffmpeg 인코딩 → 별도 스레드)
            reassemble_success = await asyncio.to_thread(
                _reassemble_video, masked_frame_dir, output_path, fps,
                video_source=video_path
            )

            if not reassemble_success:
                return SubtitleRemovalResult(
                    success=False,
                    error_message="영상 재조립에 실패했습니다",
                    frames_processed=processed_count,
                    removed_region=subtitle_region,
                )

            return SubtitleRemovalResult(
                success=True,
                output_path=output_path,
                removed_region=subtitle_region,
                frames_processed=processed_count,
            )

    except Exception as e:
        return SubtitleRemovalResult(
            success=False,
            error_message=str(e),
        )
