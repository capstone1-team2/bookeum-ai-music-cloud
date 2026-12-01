<p align="center">
  <img src="docs/images/logo.svg" alt="Book-Eum 로고" width="264">
</p>

# Book-Eum · AI Music

도서 챕터의 분위기·음악 특성을 받아 독서용 배경 음악을 생성하는 FastAPI 서버입니다. 분석 데이터를 텍스트 프롬프트로 구성하고, `facebook/musicgen-small`로 배치 추론한 결과를 WAV 파일로 반환합니다.

[시작하기](#시작하기) · [API](#api) · [배치 처리와 설정](#배치-처리와-설정) · [백엔드 연동](#백엔드-연동) · [문제 해결](#문제-해결)

## 주요 기능

- **프롬프트 구성**: 핵심 분위기에 장르·악기·템포·키워드를 조합합니다.
- **배치 생성**: 최대 4개 요청을 모아 한 번의 모델 호출로 처리합니다.
- **실행 장치 선택**: CUDA 사용 가능 여부에 따라 GPU 또는 CPU에서 실행합니다.
- **오디오 응답**: 기본 30초 분량을 생성하고 피크 정규화 후 모노 16비트 PCM WAV로 저장합니다.
- **메타데이터 전달**: 선택한 음악 속성과 생성 시간을 `X-Music-Metadata` 헤더로 반환합니다.

```text
텍스트 분석 서버 → Java 백엔드 → POST /books/chapters/ai-music
                                    ↓
                       프롬프트 구성 → 대기열 → MusicGen 배치 추론
                                    ↓
                    Java 백엔드 ← WAV 본문 + 메타데이터 헤더
```

EPUB 분석은 별도 `ai-text-analysis` 서비스에서 수행합니다. 이 서버는 OpenAI API를 호출하지 않으며 OpenAI API 키도 필요하지 않습니다.

## 시작하기

### 1. 실행 환경과 의존성

Python과 PyTorch 실행 환경, 모델을 다운로드할 네트워크 연결, 모델 캐시·WAV를 저장할 디스크 공간이 필요합니다. GPU 실행에는 CUDA를 사용할 수 있는 NVIDIA GPU와 드라이버가 필요합니다. CUDA를 사용할 수 없으면 CPU로 실행하며, 현재 코드에는 Apple Silicon MPS 선택 로직이 없습니다.

프로젝트에는 의존성 목록과 버전 잠금 파일이 없습니다. 아래는 소스 기준 설치 예시이며, Python·PyTorch·Transformers 버전 조합은 실행 환경에서 확인해야 합니다.

`ai-music` 디렉터리에서 가상환경을 만듭니다. 기존 `.gitignore`에 포함된 이름인 `venv`를 사용합니다.

```bash
python3 -m venv venv
source venv/bin/activate
```

PyTorch는 [공식 설치 안내](https://pytorch.org/get-started/locally/)에서 OS와 CUDA 환경에 맞는 명령으로 설치합니다. 나머지 의존성은 다음과 같습니다.

```bash
python -m pip install fastapi uvicorn 'pydantic>=2' transformers numpy scipy sentencepiece
```

현재 코드는 `BitsAndBytesConfig`를 import하지만 양자화에 사용하지 않습니다. `bitsandbytes`를 이용하는 별도 실행 모드는 없습니다. 모델 API와 사용 예시는 [Transformers MusicGen 문서](https://huggingface.co/docs/transformers/model_doc/musicgen)를 참고할 수 있습니다.

### 2. 서버 실행

```bash
python app_gpu_batch.py
```

기본 주소는 `0.0.0.0:8000`입니다. 시작 시 프로세서와 모델을 로드하므로, 첫 실행은 다운로드와 모델 초기화가 끝날 때까지 기다려야 합니다.

- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- OpenAPI: [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)

> [!IMPORTANT]
> `ai-text-analysis`도 기본 8000 포트를 사용합니다. 같은 호스트에서 함께 실행한다면 음악 서버를 다른 포트로 실행하고 Java의 호출 URL도 맞춰야 합니다. 아래 명령은 음악 서버를 8001 포트로 실행합니다.

```bash
python -m uvicorn app_gpu_batch:app --host 0.0.0.0 --port 8001
```

모델과 대기열은 프로세스별로 생성됩니다. GPU 메모리와 배치 동작을 확인하기 전에는 단일 워커로 실행합니다.

## API

### 음악 생성 — `POST /books/chapters/ai-music`

아래 예시는 기본 8000 포트를 사용합니다. 응답 본문과 헤더를 각각 파일로 저장합니다.

```bash
curl --fail-with-body -X POST http://localhost:8000/books/chapters/ai-music \
  -H 'Content-Type: application/json' \
  -d '{
    "isbn": "9780000000000",
    "chapter_number": 1,
    "main_mood": "melancholic",
    "emotions": ["sadness", "nostalgia"],
    "genres": ["ambient", "classical", "cinematic"],
    "instruments": ["piano", "cello", "strings"],
    "tempo": ["slow"],
    "keywords": ["reflective", "gentle", "atmospheric"]
  }' \
  --dump-header response-headers.txt \
  --output chapter.wav
```

| 필드 | 타입 | 용도 |
| --- | --- | --- |
| `isbn` | string | 도서 식별자·출력 파일명 |
| `chapter_number` | integer | 챕터 식별자·출력 파일명 |
| `main_mood` | string | 프롬프트의 핵심 분위기 |
| `emotions` | string[] | 필수 요청 필드이나 현재 프롬프트에는 사용하지 않음 |
| `genres` | string[] | 최대 2개 선택 |
| `instruments` | string[] | 최대 3개 선택 |
| `tempo` | string[] | 최대 1개 선택 |
| `keywords` | string[] | 최대 2개 선택 |

모든 필드가 필요하며 배열은 비어 있어도 됩니다. 배열 항목은 무작위로 선택하고, 모델도 샘플링을 사용하므로 같은 요청의 프롬프트와 오디오가 달라질 수 있습니다.

요청은 대기열에서 기다린 후 생성과 저장이 끝나면 응답합니다. 작업 ID를 즉시 반환하거나 나중에 콜백하는 방식은 아닙니다.

### 응답 형식

- **본문**: `audio/wav` 바이너리. 서버에도 `output/music/{isbn}_{chapter_number}.wav`로 저장됩니다.
- **헤더**: `X-Music-Metadata`에 JSON 문자열을 URL 인코딩한 값이 담깁니다.

헤더를 디코딩한 예시:

```json
{
  "isbn": "9780000000000",
  "chapter_number": 1,
  "main_mood": "melancholic",
  "final_prompt": "melancholic, ambient, classical, with piano, cello, strings, at slow tempo, featuring reflective, gentle",
  "selected_genres": ["ambient", "classical"],
  "selected_instruments": ["piano", "cello", "strings"],
  "selected_tempo": ["slow"],
  "selected_keywords": ["reflective", "gentle"],
  "generation_time_sec": 42.5,
  "batch_size": 1
}
```

`generation_time_sec`는 해당 배치의 토큰화·추론 구간 측정값이며 요청별 시간이 아닙니다. 대기열 대기, 초기 모델 로드, WAV 저장·다운로드 시간은 포함하지 않습니다. 위 값은 형식 설명용 예시입니다.

저장한 헤더는 다음과 같이 확인할 수 있습니다.

```bash
python - <<'PY'
import json
from pathlib import Path
from urllib.parse import unquote

for line in Path("response-headers.txt").read_text().splitlines():
    if line.lower().startswith("x-music-metadata:"):
        metadata = json.loads(unquote(line.split(":", 1)[1].strip()))
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
PY
```

## 배치 처리와 설정

첫 요청을 꺼낸 뒤 최대 4개가 될 때까지 다음 요청을 기다립니다. 각 추가 요청 대기에 5초 제한을 적용하며, 시간이 초과되면 모인 요청만 처리합니다. 요청을 하나씩 보내도 생성은 진행됩니다. 배치를 생성하는 동안 들어온 요청은 다음 배치에서 처리합니다.

> [!NOTE]
> 5초는 배치 전체의 대기 상한이 아닙니다. 다음 요청을 받을 때마다 타이머를 새로 적용하므로, 요청 간격에 따라 첫 요청의 배치 수집 대기가 5초보다 길어질 수 있습니다.

| 설정 | 위치 | 기본값 |
| --- | --- | --- |
| 최대 배치 크기 | `app_gpu_batch.py`의 `BATCH_SIZE` | `4` |
| 다음 요청 대기 제한 | `app_gpu_batch.py`의 `BATCH_TIMEOUT` | `5.0`초 |
| 생성 길이 | `process_batch_loop()`의 `duration_sec` | `30.0`초 |
| 모델 | `musicgen_service_batch.py`의 `model_id` | `facebook/musicgen-small` |
| 정밀도 | `musicgen_service_batch.py`의 `PERFORMANCE_MODE` | `1`: FP32, `2`: FP16 |
| 생성 옵션 | `generate_music_batch()`의 `model.generate()` | `do_sample=True`, `guidance_scale=3.0` |
| 파일 저장 경로 | `config.py`의 `MUSIC_DIR` | 소스 디렉터리 기준 `output/music/` |

이 설정들은 코드에 정의되어 있으며 `.env`로 변경하는 기능은 없습니다. FP16은 장치·라이브러리 호환성을 확인한 후 사용합니다. 샘플레이트는 모델 설정에서 읽고, 생성 토큰 수는 `duration_sec × frame_rate`로 계산합니다.

## 백엔드 연동

Java의 `AIMusicGenerateService`가 챕터 분석을 요청 JSON으로 전달합니다. 응답 헤더를 URL 디코딩해 메타데이터로 읽고, 본문은 Java 측 파일 저장소에 저장합니다.

- **호출 주소**: Java의 `GCP_URL`은 현재 고정 주소입니다. 실행 호스트·포트에 맞게 `GCP_IP` 또는 URL 구성을 변경해야 합니다.
- **저장 위치**: Java의 `MUSIC_POOL_PATH`도 개발자 로컬 경로로 고정되어 있으므로 실행 환경에 맞춰야 합니다.
- **대기 시간**: Java의 `RestTemplateConfig`는 연결 10초·읽기 5분으로 설정되어 있습니다. 대기열과 추론이 길어지면 요청이 시간 초과될 수 있습니다.
- **배치 정보 수신**: Python의 `batch_size`는 Java의 `AIMusicGenerateResponse.batchSize`로 매핑됩니다. 이 필드가 추가된 백엔드를 사용해야 합니다.

## 프로젝트 구조

```text
.
├── app_gpu_batch.py          # API·대기열·배치 처리 루프
├── music_prompt_generator.py # 음악 속성 선택·프롬프트 조합
├── musicgen_service_batch.py # 모델 로딩·배치 추론·PCM WAV 저장
├── config.py                # 결과 저장 디렉터리 생성
├── docs/images/logo.svg      # 워크스페이스의 기존 Book-Eum 로고
└── output/music/             # 실행 시 생성되는 WAV
```

## 문제 해결

| 증상 | 확인 사항 |
| --- | --- |
| 서버 시작이 오래 걸림 | 첫 모델 다운로드·캐시 접근·모델 로드 로그 확인 |
| GPU를 사용하지 않음 | `python -c 'import torch; print(torch.cuda.is_available())'`로 CUDA 인식 확인 |
| GPU 메모리 부족 | 배치 크기 축소, 단일 워커 실행, FP16 호환성 확인 |
| `dtype` 등 모델 로딩 오류 | 설치된 Transformers 버전과 `load_model()`의 인자 호환성 확인 |
| 포트가 이미 사용 중 | 텍스트 분석 서버와 겹치는지 확인하고 실행 포트 변경 |
| 요청이 오래 대기함 | 현재 배치 추론과 다음 배치 대기 로그·클라이언트 타임아웃 확인 |
| HTTP `422` | 필수 필드와 문자열 배열 타입 확인 |
| HTTP `500` | 응답 `detail`과 서버의 배치 추론·파일 저장 오류 로그 확인 |
| Java에서 응답 처리 실패 | `X-Music-Metadata` 디코딩과 `batch_size` DTO 호환성 확인 |
| `/health`가 `404` | 현재 상태 확인 API는 없음. `/docs` 또는 `/openapi.json`으로 HTTP 응답 확인 |

같은 ISBN·챕터 번호로 다시 생성하면 동일 파일명을 사용해 기존 WAV를 덮어씁니다. 대기열은 메모리에만 존재하며 재시작 후 복구, 자동 재시도, 큐 크기 제한은 구현되어 있지 않습니다. 현재 `.gitignore`는 `venv/`만 제외하므로 생성한 WAV와 예제 응답 파일은 버전 관리 대상에 포함되지 않도록 별도로 관리해야 합니다.

자동 테스트는 포함되어 있지 않습니다. 실행 환경에서는 예제 요청으로 WAV 재생과 메타데이터를 확인하고, 여러 요청을 동시에 보내 `batch_size`와 서버 로그를 확인할 수 있습니다.
