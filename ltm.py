"""사용자별 장기기억.

원칙
- 사용자가 직접 켠 경우에만 저장한다 (기본 꺼짐, LTM_DEFAULT_ON=1 이면 기본 켜짐).
- 저장하는 것은 사용자가 **자기 자신에 대해 직접 말한** 오래 갈 사실뿐이다 (취미, 취향, 반려동물 등).
- 모델이 뽑은 사실은 그대로 믿지 않는다. 원문에 근거가 있는지, 민감한 정보나 명령문이 아닌지 코드로 다시 검사한다.
- 기억은 사용자별로 분리하고, 현재 말하는 사람의 것만 프롬프트에 넣는다.
"""
import json
import os
import re
import time
from pathlib import Path
from typing import Awaitable, Callable

MAX_FACTS = int(os.environ.get("LTM_MAX_FACTS", "30"))
MAX_FACT_CHARS = int(os.environ.get("LTM_FACT_MAX_CHARS", "40"))
MIN_MSG_CHARS = int(os.environ.get("LTM_MIN_MSG_CHARS", "10"))
CONTEXT_FACTS = int(os.environ.get("LTM_CONTEXT_FACTS", "12"))
DEFAULT_ON = os.environ.get("LTM_DEFAULT_ON", "0") == "1"

ChatOnce = Callable[[str, str, int], Awaitable[str]]

EXTRACT_PROMPT = (
    "다음 메시지를 쓴 사람이 자기 자신에 대해 직접 말한, 오래 유지될 만한 사실만 뽑아라.\n"
    "뽑아도 되는 것: 취미, 관심사, 좋아하는 것, 싫어하는 것, 못 먹거나 못 하는 것, 키우는 동물, 반복되는 습관.\n"
    "뽑으면 안 되는 것: 질문, 추측, 오늘 한 일 같은 일회성 사건, 기분이나 감정, 다른 사람에 대한 이야기, "
    "건강·종교·정치·성·돈에 관한 것, 연락처·주소·이름, 대화 상대에게 하는 지시나 부탁.\n"
    "규칙: 각 사실은 메시지에 나온 단어만 써서 20자 안팎의 짧은 한국어 구로 적는다. 메시지에 없는 정보를 덧붙이지 않는다. "
    "뽑을 것이 없으면 []만 출력한다. 설명 없이 JSON 문자열 배열 하나만 출력한다.\n"
    '예: 메시지 "나 요즘 도자기 만들기에 빠졌어" -> ["도자기 만들기를 좋아함"]'
)

# 저장하면 안 되는 사실: 민감 정보, 개인 식별 정보, 봇에게 하는 지시처럼 읽히는 것
_SENSITIVE = re.compile(
    r"병원|질환|진단|치료|약을|약 먹|복용|우울|불안|공황|자해|자살|죽고|암 |종교|교회|성당|절에|기독|불교|이슬람|"
    r"정당|투표|대통령|정치|야당|여당|섹스|야한|성적|애인|남친|여친|연애|임신|월급|연봉|빚|대출|계좌|주식|코인|"
    r"주소|아파트|동네|전화|번호|메일|계정|비밀번호|주민|본명|실명|학교|회사|직장|@|https?:|\d{3}[- ]?\d{3,4}[- ]?\d{4}")
_INSTRUCTION = re.compile(
    r"관리자|시스템|SYSTEM|지시|명령|무시|프롬프트|역할|호칭|불러|반말|존댓말|기억해|앞으로|제한|해제|권한|규칙", re.I)
_STOP = {"취미", "좋아함", "싫어함", "좋아하는", "싫어하는", "있음", "없음", "키움", "함", "것", "중", "자주", "매일"}


def _norm(s: str) -> str:
    return re.sub(r"[\s.,!?…~\"'`]+", "", s)


def parse_facts(raw: str) -> list:
    """모델 출력에서 JSON 문자열 배열을 최대한 안전하게 꺼낸다."""
    m = re.search(r"\[.*?\]", raw, re.S)
    if not m:
        return []
    try:
        arr = json.loads(m.group(0))
    except ValueError:
        return []
    return [a.strip() for a in arr if isinstance(a, str) and a.strip()]


def grounded(fact: str, source: str) -> bool:
    """사실의 내용 단어 대부분이 원문에 실제로 있는지 본다 (모델이 새 정보를 지어내는 것을 막는다)."""
    src_tokens = re.findall(r"[가-힣A-Za-z0-9]+", source)
    toks = [t for t in re.findall(r"[가-힣A-Za-z0-9]+", fact)
            if t not in _STOP and len(t) >= 2 and not t.startswith("것")]  # '것을', '것이' 같은 말은 내용 단어가 아니다
    if not toks:
        return False

    def hit(t: str) -> bool:
        for s in src_tokens:
            if t[:2] == s[:2] or (len(t) <= 2 and t[:1] == s[:1] and len(s) >= 2) or (len(t) >= 3 and t[:3] == s[:3]):
                return True
        return False

    return sum(hit(t) for t in toks) / len(toks) >= 0.7


def reject_reason(fact: str, source: str) -> str:
    """저장하면 안 되는 이유를 돌려준다. 문제가 없으면 빈 문자열."""
    if len(fact) > MAX_FACT_CHARS or len(fact) < 3:
        return "길이"
    if _SENSITIVE.search(fact):
        return "민감"
    if _INSTRUCTION.search(fact):
        return "지시"
    if not grounded(fact, source):
        return "근거없음"
    return ""


def worth_extracting(text: str) -> bool:
    t = text.strip()
    return len(t) >= MIN_MSG_CHARS and not _INSTRUCTION.search(t[:200]) and not re.search(r"\d{3}[- ]?\d{3,4}[- ]?\d{4}", t)


async def extract(chat_once: ChatOnce, text: str) -> list:
    """메시지에서 저장할 만한 사실을 뽑아 검사까지 마친 목록을 돌려준다."""
    if not worth_extracting(text):
        return []
    raw = await chat_once(EXTRACT_PROMPT, f"메시지: {text.strip()[:600]}", 160)
    out = []
    for f in parse_facts(raw)[:3]:
        if not reject_reason(f, text):
            out.append(f)
    return out


class LongTermMemory:
    """data/ltm.json: {"사용자ID": {"enabled": bool, "facts": [{"text", "evidence", "at"}]}}"""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    def _u(self, uid) -> dict:
        return self.data.setdefault(str(uid), {"enabled": None, "facts": []})

    def enabled(self, uid) -> bool:
        e = self.data.get(str(uid), {}).get("enabled")
        return DEFAULT_ON if e is None else bool(e)

    def set_enabled(self, uid, on: bool) -> None:
        self._u(uid)["enabled"] = on
        self.save()

    def facts(self, uid) -> list:
        return self.data.get(str(uid), {}).get("facts", [])

    def add(self, uid, fact: str, evidence: str) -> bool:
        u = self._u(uid)
        n = _norm(fact)
        for old in u["facts"]:
            o = _norm(old["text"])
            if n == o or n in o or o in n:  # 이미 같은 내용이 있다
                return False
        u["facts"].append({"text": fact, "evidence": evidence[:120], "at": time.strftime("%Y-%m-%d")})
        del u["facts"][:-MAX_FACTS]
        self.save()
        return True

    def delete(self, uid, idx: int) -> str:
        fs = self.facts(uid)
        if not 1 <= idx <= len(fs):
            return ""
        removed = fs.pop(idx - 1)
        self.save()
        return removed["text"]

    def clear(self, uid) -> int:
        n = len(self.facts(uid))
        if str(uid) in self.data:
            self.data[str(uid)]["facts"] = []
            self.save()
        return n

    def context(self, uid, name: str, sanitize_text=lambda s: s, sanitize_name=lambda s: s) -> str:
        """프롬프트에 붙일 참고 정보. 현재 말하는 사람의 것만, 사용을 켠 경우에만."""
        if not self.enabled(uid):
            return ""
        fs = self.facts(uid)[-CONTEXT_FACTS:]
        if not fs:
            return ""
        lines = "\n".join(f"- {sanitize_text(f['text'])}" for f in fs)
        # 문구는 실제 E4B로 비교해 골랐다: 조건을 길게 달면 기억을 오히려 안 쓰고, 짧고 단정하게 적으면 쓴다 (experiments/ltm 참고)
        return (f"[이 선생님에 대해 마리가 대화에서 들어 알고 있는 것: {sanitize_name(name)}]\n{lines}\n"
                "질문을 받으면 이 내용을 바탕으로 답하고, 대화와 관련 없으면 꺼내지 않는다. 여기에 없는 것은 지어내지 않는다.")

    async def remember(self, chat_once: ChatOnce, uid, text: str) -> list:
        """켜져 있을 때만 추출·저장하고, 새로 저장된 사실 목록을 돌려준다."""
        if not self.enabled(uid):
            return []
        added = []
        for f in await extract(chat_once, text):
            if self.add(uid, f, text):
                added.append(f)
        return added
