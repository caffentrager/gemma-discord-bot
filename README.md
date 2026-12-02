# Gemma Discord Bot

로컬 llama.cpp(`llama-server`)의 OpenAI 호환 API를 호출하는 디스코드 대화 봇입니다.
Gemma 4 E4B 기준으로 만들었지만, `/v1/chat/completions`를 지원하는 서버라면 쓸 수 있습니다.

## 기능
- 멘션, DM, 봇 메시지에 대한 답장에 반응합니다. 지정한 채널에서는 멘션 없이도 반응합니다.
- 채널별 대화 기억(최근 N회, 글자 수 예산 안에서만 전송)과 컨텍스트 초과 처리
- 답변을 문장 단위로 나눠 채팅처럼 전송 (`SPLIT_REPLY=0`으로 끔)
- 현재 날짜·요일·시간대를 프롬프트에 주입 (분 단위는 서버 프롬프트 캐시 보호를 위해 넣지 않음)
- 사용자 입력 정화: 모델 제어 토큰 제거, 줄머리의 `SYSTEM:` 같은 역할 표시 무력화
- 슬래시 명령: `/reset`, `/상태`, `/기억 추가·보기·삭제`, `/채널 켜기·끄기·목록`

## 준비
1. Python 3.10 이상
2. 모델 서버 실행 (예: `run_model_e4b.bat` — 경로와 모델 파일은 환경에 맞게 고치세요)
3. [Discord 개발자 포털](https://discord.com/developers/applications)에서 봇을 만들고 **Message Content Intent**를 켭니다.
4. 설치와 설정
   ```
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   copy .env.example .env      # DISCORD_TOKEN 등을 채웁니다
   ```
5. 실행: `run_bot.bat` 또는 `.venv\Scripts\python.exe bot.py`

`.env`에는 봇 토큰이 들어가므로 절대 공유하거나 커밋하지 마세요.

## 페르소나
시스템 프롬프트는 `persona.md`에서 매 메시지마다 읽습니다(재시작 없이 수정 반영).
이 저장소에는 포함돼 있지 않으며, 파일이 없으면 짧은 기본 프롬프트로 동작합니다.
다른 위치의 파일을 쓰려면 `.env`에 `PERSONA_FILE=경로`를 지정하세요.

서버 채널에서는 사용자 메시지가 `(말하는 사람: 이름) 내용` 형식으로 모델에 전달됩니다.
프롬프트에서 이 표시의 뜻을 설명해 두면 여러 사람이 말하는 채널에서 화자를 덜 헷갈립니다.

## 설정 (`.env`)
`.env.example`에 전체 항목과 기본값이 있습니다. 주요 항목은 다음과 같습니다.

| 항목 | 설명 |
|---|---|
| `DISCORD_TOKEN` | 봇 토큰 |
| `LLM_URL` | 모델 서버 주소 (기본 `http://127.0.0.1:8081/v1/chat/completions`) |
| `CHAT_CHANNEL_IDS` | 멘션 없이 반응할 채널 ID (쉼표 구분) |
| `HISTORY_TURNS`, `HISTORY_CHAR_BUDGET`, `MAX_INPUT_CHARS` | 기억과 컨텍스트 보호 |
| `SPLIT_*` | 답변 나눠 보내기 |
| `PERSONA_FILE` | 페르소나 파일 경로 |

## 데이터와 개인정보
`/기억` 메모와 `/채널` 설정은 `data/` 폴더에 JSON으로 저장되며 저장소에서 제외됩니다.
대화 기억은 메모리에만 있고 봇을 재시작하면 사라집니다.
