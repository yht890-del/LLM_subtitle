import shlex
import subprocess
import os
from typing import Optional


def get_video_height(video_path: str) -> int:
    """
    FFprobe를 사용하여 영상의 높이(해상도)를 추출한다.

    Args:
        video_path: 영상 파일 경로

    Returns:
        영상 높이 (픽셀). 실패 시 기본값 1080 반환.
    """
    try:
        probe_cmd = [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=height",
            "-of", "csv=p=0",
            video_path,
        ]
        result = subprocess.run(
            probe_cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        height = int(result.stdout.strip())
        return height if height > 0 else 1080
    except Exception:
        # FFprobe 실패 시 기본값 반환 (1080p 기준)
        return 1080


def calculate_font_size(video_path: str, font_size: Optional[int] = None) -> int:
    """
    영상 해상도(높이)에 기반하여 적절한 폰트 크기를 계산한다.

    공식: font_size = max(16, int(height / 30))
    - 720p (height=720): int(720/30)=24 → 24
    - 1080p (height=1080): int(1080/30)=36 → 36
    - 4K (height=2160): int(2160/30)=72 → 72

    Args:
        video_path: 영상 파일 경로
        font_size: 명시적으로 지정된 폰트 크기. None일 경우 자동 계산.

    Returns:
        최종 사용할 폰트 크기 (최소 16, 최대 height/30 기반)
    """
    if font_size is not None and font_size > 0:
        return font_size

    height = get_video_height(video_path)
    calculated_size = max(16, int(height / 30))
    return calculated_size


async def burn_subtitles(
    video_path: str,
    srt_path: str,
    output_path: str,
    font_name: str = "DejaVu-Sans",
    font_size: Optional[int] = None,  # None이면 해상도 기반 자동 계산
    font_color: str = "&Hffffff",  # 흰색
    outline_color: str = "&H000000",  # 검은색
    outline_width: int = 2,
    margin_v: int = 20,
) -> bool:
    """
    ffmpeg를 사용하여 .srt 자막 파일을 영상에 번입(번인)한다.

    Args:
        video_path: 입력 영상 파일 경로
        srt_path: .srt 자막 파일 경로
        output_path: 출력 영상 파일 경로
        font_name: 폰트 이름 (기본값: DejaVu-Sans)
        font_size: 폰트 크기. None일 경우 영상 해상도 기반 자동 계산 (max(16, height/30))
        font_color: 글자 색상 (기본값: 흰색 &Hffffff)
        outline_color: 외곽선 색상 (기본값: 검은색 &H000000)
        outline_width: 외곽선 너비 (기본값: 2)
        margin_v: 수직 여백 (기본값: 20)

    Returns:
        성공 시 True, 실패 시 False

    Raises:
        FileNotFoundError: 입력 파일이 존재하지 않을 경우
        RuntimeError: ffmpeg 처리 중 오류가 발생한 경우
    """
    # 입력 파일 존재 확인
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video_path}")
    if not os.path.exists(srt_path):
        raise FileNotFoundError(f"자막 파일을 찾을 수 없습니다: {srt_path}")

    # 해상도 기반 폰트 크기 자동 계산
    final_font_size = calculate_font_size(video_path, font_size)

    # 자막 스타일 구성
    style_options = (
        f"FontName={font_name},"
        f"FontSize={final_font_size},"
        f"PrimaryColour={font_color},"
        f"OutlineColour={outline_color},"
        f"BorderStyle=1,"
        f"Outline={outline_width},"
        f"MarginV={margin_v},"
        f"Alignment=2,"
        f"Shadow=0,"
        f"MarginL=10,"
        f"MarginR=10"
    )

    # subtitles 필터 구성 — 파일 경로에 특수 문자(공백, 인용부호 등) 포함 시
    # shlex.quote()로 이스케이프 처리하여 ffmpeg 파싱 오류 방지
    srt_escaped = shlex.quote(str(srt_path))
    ass_filter = f"subtitles='{srt_escaped}':force_style='{style_options}'"

    # ffmpeg 명령어 구성
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", ass_filter,
        "-map", "0:v:0",     # 비디오 스트림만 매핑 (원본 자막 스트림 배제)
        "-map", "0:a?",      # 오디오 스트림 존재 시 매핑 (선택적)
        "-c:v", "libx264",   # 명시적 H.264 코덱 지정
        "-crf", "28",        # CRF 28 — 용량 30-40% 감소 (기본값 23 대비)
        "-preset", "medium", # 인코딩 속도/압축률 균형
        "-c:a", "copy",      # 오디오 스트림 복사 (재인코딩 방지)
        "-y",                # 기존 파일 덮어쓰기
        str(output_path),
    ]

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=3600,  # 최대 1시간 허용,
        )
        return True
    except subprocess.TimeoutExpired:
        raise RuntimeError("ffmpeg 처리 시간이 초과되었습니다 (1시간)")
    except subprocess.CalledProcessError as e:
        error_message = e.stderr if e.stderr else str(e)
        raise RuntimeError(f"ffmpeg 처리 중 오류가 발생했습니다: {error_message}")


async def burn_subtitles_with_font_file(
    video_path: str,
    srt_path: str,
    output_path: str,
    font_path: Optional[str] = None,
    font_size: Optional[int] = None,  # None이면 해상도 기반 자동 계산
    font_color: str = "&Hffffff",
    outline_color: str = "&H000000",
    outline_width: int = 2,
    margin_v: int = 20,
) -> bool:
    """
    사용자 지정 폰트 파일을 사용하여 .srt 자막을 영상에 번입한다.

    Args:
        video_path: 입력 영상 파일 경로
        srt_path: .srt 자막 파일 경로
        output_path: 출력 영상 파일 경로
        font_path: TTF/TTC 폰트 파일 경로 (기본값: 시스템 폰트 사용)
        font_size: 폰트 크기. None일 경우 영상 해상도 기반 자동 계산 (max(16, height/30))
        font_color: 글자 색상 (기본값: 흰색 &Hffffff)
        outline_color: 외곽선 색상 (기본값: 검은색 &H000000)
        outline_width: 외곽선 너비 (기본값: 2)
        margin_v: 수직 여백 (기본값: 20)

    Returns:
        성공 시 True, 실패 시 False

    Raises:
        FileNotFoundError: 입력 파일이 존재하지 않을 경우
        RuntimeError: ffmpeg 처리 중 오류가 발생한 경우
    """
    # 입력 파일 존재 확인
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video_path}")
    if not os.path.exists(srt_path):
        raise FileNotFoundError(f"자막 파일을 찾을 수 없습니다: {srt_path}")

    # 폰트 파일 경로 확인
    if font_path and not os.path.exists(font_path):
        raise FileNotFoundError(f"폰트 파일을 찾을 수 없습니다: {font_path}")

    # 폰트 이름 추출 (파일명에서 확장자 제거)
    if font_path:
        font_name = os.path.splitext(os.path.basename(font_path))[0]
    else:
        font_name = "DejaVu-Sans"

    # 해상도 기반 폰트 크기 자동 계산
    final_font_size = calculate_font_size(video_path, font_size)

    # 자막 스타일 구성
    style_options = (
        f"FontName={font_name},"
        f"FontSize={final_font_size},"
        f"PrimaryColour={font_color},"
        f"OutlineColour={outline_color},"
        f"BorderStyle=1,"
        f"Outline={outline_width},"
        f"MarginV={margin_v},"
        f"Alignment=2,"
        f"Shadow=0,"
        f"MarginL=10,"
        f"MarginR=10"
    )

    # subtitles 필터 구성 — 파일 경로에 특수 문자(공백, 인용부호 등) 포함 시
    # shlex.quote()로 이스케이프 처리하여 ffmpeg 파싱 오류 방지
    srt_escaped = shlex.quote(str(srt_path))
    ass_filter = f"subtitles='{srt_escaped}':force_style='{style_options}'"

    # 폰트 파일이 제공된 경우 fontfile 옵션 추가
    if font_path:
        font_escaped = shlex.quote(str(font_path))
        ass_filter = f"fontfile='{font_escaped}':{ass_filter}"

    # ffmpeg 명령어 구성
    cmd = [
        "ffmpeg",
        "-i", str(video_path),
        "-vf", ass_filter,
        "-map", "0:v:0",     # 비디오 스트림만 매핑 (원본 자막 스트림 배제)
        "-map", "0:a?",      # 오디오 스트림 존재 시 매핑 (선택적)
        "-c:v", "libx264",   # 명시적 H.264 코덱 지정
        "-crf", "28",        # CRF 28 — 용량 30-40% 감소 (기본값 23 대비)
        "-preset", "medium", # 인코딩 속도/압축률 균형
        "-c:a", "copy",      # 오디오 스트림 복사 (재인코딩 방지)
        "-y",                # 기존 파일 덮어쓰기
        str(output_path),
    ]

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        return True
    except subprocess.TimeoutExpired:
        raise RuntimeError("ffmpeg 처리 시간이 초과되었습니다 (1시간)")
    except subprocess.CalledProcessError as e:
        error_message = e.stderr if e.stderr else str(e)
        raise RuntimeError(f"ffmpeg 처리 중 오류가 발생했습니다: {error_message}")
