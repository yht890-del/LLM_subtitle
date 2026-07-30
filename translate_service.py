import asyncio
import httpx
import logging
import re
from typing import List, Optional

logger = logging.getLogger(__name__)


class TranslateService:
    """LM Studio 로컬 API를 사용하여 자막 텍스트를 한국어로 번역하는 서비스."""

    TRANSLATION_PROMPT = (
        "다음 텍스트를 한국어 자막으로 자연스럽게 번역하세요. "
        "간결하게 번역하고, 자막 스타일에 맞게 짧은 문장으로 작성하세요. "
        "마크다운 포맷(**, *, _, 등)을 절대 사용하지 마세요. "
        "번역된 문장만 그대로 출력하세요."
    )

    BATCH_TRANSLATION_PROMPT = (
        "다음 텍스트들을 한국어 자막으로 자연스럽게 번역하세요. "
        "각 번호에 해당하는 번역문을 한 줄씩 작성하고, "
        "번호와 번역문 사이에 공백 하나를 두세요. "
        "간결하게 번역하고, 자막 스타일에 맞게 짧은 문장으로 작성하세요. "
        "마크다운 포맷(**, *, _, 등)을 절대 사용하지 마세요. "
        "번역된 문장만 그대로 출력하세요.\n\n"
    )

    BATCH_TRANSLATION_PROMPT_WITH_CONTEXT = (
        "다음 텍스트들을 한국어 자막으로 자연스럽게 번역하세요. "
        "각 번호에 해당하는 번역문을 한 줄씩 작성하고, "
        "번호와 번역문 사이에 공백 하나를 두세요. "
        "간결하게 번역하고, 자막 스타일에 맞게 짧은 문장으로 작성하세요. "
        "마크다운 포맷(**, *, _, 등)을 절대 사용하지 마세요. "
        "번역된 문장만 그대로 출력하세요.\n\n"
    )

    def __init__(self, base_url: str = "http://100.106.32.126", port: int = 1234):
        self.base_url = f"{base_url}:{port}"
        # httpx.AsyncClient 인스턴스 재사용 (연결 풀링으로 성능 향상)
        self.client = httpx.AsyncClient(timeout=180.0)

    async def test_connection(self) -> bool:
        """LM Studio API 연결 테스트."""
        try:
            # 연결 테스트는 별도 짧은 타임아웃 클라이언트 사용
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/v1/models")
                return response.status_code == 200
        except (httpx.ConnectError, httpx.TimeoutException):
            return False

    async def get_models(self) -> List[str]:
        """사용 가능한 모델 목록 조회."""
        # 모델 조회는 별도 짧은 타임아웃 클라이언트 사용
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(f"{self.base_url}/v1/models")
            response.raise_for_status()
            data = response.json()
            return [model["id"] for model in data.get("data", [])]

    async def close(self):
        """httpx.AsyncClient 인스턴스 닫기."""
        await self.client.aclose()

    async def translate_text(
        self,
        text: str,
        model: Optional[str] = None,
    ) -> str:
        """단일 텍스트를 한국어로 번역."""
        # 모델이 지정되지 않았으면 첫 번째 사용 가능한 모델을 사용
        if model is None:
            models = await self.get_models()
            if not models:
                raise RuntimeError("사용 가능한 LM Studio 모델이 없습니다.")
            model = models[0]

        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": self.TRANSLATION_PROMPT},
                {"role": "user", "content": text},
            ],
            "temperature": 0.3,
            "max_tokens": 512,
        }

        # 재사용 클라이언트 사용 (연결 풀링으로 성능 향상)
        max_retries = 3
        last_exception = None

        for attempt in range(max_retries):
            response = await self.client.post(
                f"{self.base_url}/v1/chat/completions", json=payload
            )

            # 5xx 서버 오류 시 재시도
            if response.status_code >= 500:
                last_exception = httpx.HTTPStatusError(
                    f"서버 오류 (HTTP {response.status_code})",
                    request=response.request,
                    response=response,
                )
                if attempt < max_retries - 1:
                    await asyncio.sleep(1)
                    continue
            else:
                response.raise_for_status()
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                # 마크다운 포맷 기호 제거
                content = re.sub(r'\*+', '', content)  # **bold**, *italic*
                content = re.sub(r'_+', '', content)   # _italic_
                content = re.sub(r'`+', '', content)   # `code`
                content = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', content)  # [링크](url)
                return content

        # 재시도 모두 실패 시 빈 문자열 반환 (전체 파이프라인 중단 방지)
        logger.warning("번역 재시도 %d회 실패: %s", max_retries, last_exception)
        return ""

    async def translate_batch(
        self,
        texts: List[str],
        model: Optional[str] = None,
        batch_size: int = 5,
        all_texts: Optional[List[str]] = None,
    ) -> List[str]:
        """
        여러 텍스트를 배치 단위로 일괄 번역.

        Args:
            texts: 번역할 텍스트 목록
            model: 사용할 모델명 (None이면 첫 번째 사용 가능 모델)
            batch_size: 한 번에 전송할 텍스트 개수 (기본값 5)
            all_texts: 전체 텍스트 목록 — 이전 세그먼트 컨텍스트 포함용 (선택적)

        Returns:
            번역된 텍스트 목록
        """
        if not texts:
            return []

        # 모델이 지정되지 않았으면 첫 번째 사용 가능한 모델을 사용
        if model is None:
            models = await self.get_models()
            if not models:
                raise RuntimeError("사용 가능한 LM Studio 모델이 없습니다.")
            model = models[0]

        results: List[str] = []

        # all_texts가 제공되지 않았으면 texts를 전체 텍스트로 사용
        full_texts = all_texts if all_texts is not None else texts

        # 텍스트를 배치 단위로 분할 — 인덱스를 직접 추적하여 중복 텍스트 버그 방지
        global_start_idx = 0
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]

            # 이전 1~2개 세그먼트를 컨텍스트로 포함
            context_start = max(0, global_start_idx - 2)
            context_end = global_start_idx
            previous_context = full_texts[context_start:context_end]

            # 다음 배치를 위한 인덱스 업데이트
            global_start_idx += len(batch_texts)

            # 배치 프롬프트 생성: 번호 매겨서 여러 문장 묶기
            numbered_texts = "\n".join(
                f"{idx + 1}. {text}" for idx, text in enumerate(batch_texts)
            )

            # 컨텍스트가 있으면 포함하여 프롬프트 구성
            if previous_context:
                context_lines = "\n".join(f"- {txt}" for txt in previous_context)
                prompt_text = (
                    self.BATCH_TRANSLATION_PROMPT_WITH_CONTEXT
                    + f"이전 문맥:\n{context_lines}\n\n"
                    + "번역할 문장들:\n"
                    + numbered_texts
                    + "\n\n위 맥락을 고려하여 자연스러운 한국어로 번역하세요."
                )
            else:
                prompt_text = (
                    self.BATCH_TRANSLATION_PROMPT
                    + "번역할 문장들:\n"
                    + numbered_texts
                )

            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": self.BATCH_TRANSLATION_PROMPT_WITH_CONTEXT if previous_context else self.BATCH_TRANSLATION_PROMPT},
                    {"role": "user", "content": prompt_text},
                ],
                "temperature": 0.3,
                "max_tokens": 1024,
            }

            # 배치 번역 요청 (재시도 로직 포함)
            max_retries = 3
            last_exception = None
            batch_translated: Optional[List[str]] = None

            for attempt in range(max_retries):
                response = await self.client.post(
                    f"{self.base_url}/v1/chat/completions", json=payload
                )

                if response.status_code >= 500:
                    last_exception = httpx.HTTPStatusError(
                        f"서버 오류 (HTTP {response.status_code})",
                        request=response.request,
                        response=response,
                    )
                    if attempt < max_retries - 1:
                        await asyncio.sleep(1)
                        continue
                else:
                    response.raise_for_status()
                    data = response.json()
                    content = data["choices"][0]["message"]["content"]

                    # 마크다운 포맷 기호 제거
                    content = re.sub(r'\*+', '', content)
                    content = re.sub(r'_+', '', content)
                    content = re.sub(r'`+', '', content)
                    content = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', content)

                    # 번호 매겨진 응답 파싱 (예: "1. 번역문1\n2. 번역문2")
                    batch_translated = self._parse_batch_response(
                        content, len(batch_texts)
                    )
                    break

            if batch_translated is None:
                # 배치 번역 실패 시 개별 번역으로 폴백
                logger.warning("배치 번역 재시도 %d회 실패: %s", max_retries, last_exception)
                for text in batch_texts:
                    translated = await self.translate_text(text, model=model)
                    results.append(translated)
            else:
                results.extend(batch_translated)

        return results

    def _parse_batch_response(self, content: str, expected_count: int) -> List[str]:
        """
        배치 번역 응답을 파싱하여 개별 번역문 목록으로 반환.

        Args:
            content: LLM의 배치 번역 응답 텍스트
            expected_count: 기대하는 번역문 개수

        Returns:
            파싱된 번역문 목록 (실패 시 빈 문자열로 채움)
        """
        results: List[str] = []
        lines = [line.strip() for line in content.split("\n") if line.strip()]

        # 번호 매겨진 줄 추출 (예: "1. 번역문", "2. 번역문")
        numbered_pattern = re.compile(r'^\d+\.\s*(.+)$')
        for line in lines:
            match = numbered_pattern.match(line)
            if match:
                results.append(match.group(1))

        # 기대하는 개수보다 적으면 빈 문자열로 채움
        while len(results) < expected_count:
            results.append("")

        return results[:expected_count]
