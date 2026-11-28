"""Every attempt any agent made, in one SQLite file."""

import dataclasses
import sqlite3
import threading
import time


@dataclasses.dataclass
class Attempt:
    agent: str
    code: str
    status: str  # correct | wrong | cheat | error
    kind: str | None = None
    cand_ms: float | None = None
    base_ms: float | None = None
    speed: str | None = None
    feedback: str = ""
    in_tok: int = 0
    out_tok: int = 0
    cost_usd: float = 0.0
    id: int | None = None
    ts: float = dataclasses.field(default_factory=time.time)


FIELDS = [f.name for f in dataclasses.fields(Attempt) if f.name != "id"]


class Archive:
    def __init__(self, path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        cols = ", ".join(FIELDS)
        self._db.execute(f"CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
        self._db.commit()

    def _rows(self, sql, args=()):
        with self._lock:
            rows = self._db.execute(f"SELECT id, {', '.join(FIELDS)} FROM attempts {sql}", args).fetchall()
        return [Attempt(**dict(zip(["id"] + FIELDS, r))) for r in rows]

    def add(self, a: Attempt) -> Attempt:
        with self._lock:
            cur = self._db.execute(f"INSERT INTO attempts ({', '.join(FIELDS)}) VALUES ({', '.join('?' * len(FIELDS))})",
                                   [getattr(a, f) for f in FIELDS])
            self._db.commit()
        a.id = cur.lastrowid
        return a

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]

    def recent(self, n: int) -> list[Attempt]:
        return self._rows("ORDER BY id DESC LIMIT ?", (n,))

    def best(self) -> Attempt | None:
        """Fastest judged-correct attempt; cheats and wrong answers never qualify."""
        rows = self._rows("WHERE status = 'correct' ORDER BY cand_ms IS NULL, cand_ms ASC, id DESC LIMIT 1")
        return rows[0] if rows else None
