"""프롬프트에 붙이는 사실 기반 블록 두 가지.

1) ConversationLog: 사용자별 "언제 대화했는지" 기록. 모델에게 요약을 시키지 않고 타임스탬프로만 계산하므로 틀릴 수 없다.
   장기기억을 켠 사용자에게만 남기고, 켠 날부터의 기록임을 블록에 밝혀서 "기록 이전"을 "없었다"고 단정하지 않는다.
2) daily_block: 캐릭터의 "오늘 일과". 날짜를 시드로 하루 동안 고정되고(모든 사용자에게 같다), 후보 문장은 파일에서 읽는다.
   후보 파일이 없으면 블록을 만들지 않는다 (캐릭터별 내용은 코드에 넣지 않는다).
"""
import datetime as dt
import json
import random
from pathlib import Path

KST = dt.timezone(dt.timedelta(hours=9))
KEEP_DAYS = 60


def _now(now):
    return now or dt.datetime.now(KST)


class ConversationLog:
    """{"사용자ID": {"since": "YYYY-MM-DD", "days": {"YYYY-MM-DD": 횟수}}} — 날짜와 횟수만 저장한다."""

    def __init__(self, path) -> None:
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

    def start(self, uid, now=None) -> None:
        """기록을 시작한 날을 정해 둔다 (이미 있으면 유지)."""
        u = self.data.setdefault(str(uid), {"since": _now(now).date().isoformat(), "days": {}})
        u.setdefault("since", _now(now).date().isoformat())
        self.save()

    def record(self, uid, now=None) -> None:
        n = _now(now)
        u = self.data.setdefault(str(uid), {"since": n.date().isoformat(), "days": {}})
        d = n.date().isoformat()
        u["days"][d] = u["days"].get(d, 0) + 1
        for old in sorted(u["days"])[:-KEEP_DAYS]:
            del u["days"][old]
        self.save()

    def clear(self, uid) -> None:
        if self.data.pop(str(uid), None) is not None:
            self.save()

    def span(self, uid) -> int:
        return len(self.data.get(str(uid), {}).get("days", {}))

    def block(self, uid, name: str, facts=(), now=None, sanitize_name=lambda s: s) -> str:
        n = _now(now)
        today = n.date()
        u = self.data.get(str(uid), {})
        days, since = u.get("days", {}), u.get("since", today.isoformat())
        t_iso, y = today.isoformat(), (today - dt.timedelta(days=1)).isoformat()
        lines = [f"- 기록은 {since}부터 남기기 시작했다. 그 이전은 알 수 없다."]
        c = days.get(t_iso, 0)
        lines.append("- 오늘: 지금 처음 이야기하는 중" if c == 0 else f"- 오늘: 이미 {c}번 이야기함")
        if y in days:
            lines.append(f"- 어제: 대화함 ({days[y]}번)")
        elif y >= since:
            lines.append("- 어제: 대화한 기록 없음")
        else:
            lines.append("- 어제: 기록을 남기기 전이라 알 수 없음")
        prior = sorted(d for d in days if d < t_iso)
        if prior:
            gap = (today - dt.date.fromisoformat(prior[-1])).days
            lines.append(f"- 지난번 대화: {gap}일 전")
            said = [f["text"] for f in facts if f.get("at") == prior[-1]][:3]
            if said:
                lines.append("- 그날 선생님이 알려 준 것: " + ", ".join(said))
        else:
            lines.append("- 지난번 대화: 기록 없음")
        return (f"[이 선생님과 마리의 대화 기록: {sanitize_name(name)}]\n" + "\n".join(lines) +
                "\n기록에 없는 일은 함께 겪었다고 말하지 않는다.")


_pool_cache: dict = {}


def _load_pool(path) -> dict:
    p = Path(path)
    try:
        m = p.stat().st_mtime
    except OSError:
        return {}
    hit = _pool_cache.get(str(p))
    if hit and hit[0] == m:
        return hit[1]
    try:
        pool = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pool = {}
    _pool_cache[str(p)] = (m, pool)
    return pool


# (구간 이름, 표시 이름, 시작 시각, 고를 개수)
_PERIODS = (("morning", "아침", 6, 1), ("afternoon", "오후", 12, 2), ("evening", "저녁", 18, 1))


def daily_block(pool_path, now=None, who: str = "마리") -> str:
    """오늘 일과. 지금 시각까지 시작된 구간만 보여 준다 (아침에 저녁 일을 말하지 않게)."""
    if not pool_path:
        return ""
    pool = _load_pool(pool_path)
    if not pool:
        return ""
    n = _now(now)
    # 새벽(0~6시)에는 방금 끝난 하루를 '오늘'이라고 부르므로 직전 날의 하루 전체를 쓴다.
    if n.hour < 6:
        day, hour = (n - dt.timedelta(days=1)).date(), 24
    else:
        day, hour = n.date(), n.hour
    rng = random.Random(day.isoformat())  # 같은 날은 항상 같은 일과
    lines = []
    for key, label, start, k in _PERIODS:
        items = [s for s in pool.get(key, []) if isinstance(s, str) and s.strip()]
        picked = rng.sample(items, min(k, len(items))) if items else []
        if picked and hour >= start:
            lines.append(f"- {label}: " + " / ".join(p.strip() for p in picked))
    if not lines:
        return ""
    return (f"[{who}의 오늘 일과 — 오늘 하루만 이 내용으로 말한다]\n" + "\n".join(lines) +
            f"\n({who} 혼자 보낸 하루이며 선생님과 함께 겪은 일이 아니다. 여기에 없는 일은 지어내지 않는다.)")
