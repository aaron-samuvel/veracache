"""Cache stores.

* PgVectorStore  - PostgreSQL + pgvector, HNSW index, cosine distance (production).
* SQLiteStore    - zero-setup fallback: SQLite file + numpy brute-force search.
* MemoryStore    - in-process, used by the evaluation harness and unit tests.

All share the same small interface so the proxy does not care which is used.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field

import numpy as np

TENANT_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def tenant_of(namespace: str) -> str:
    return namespace.split(":", 1)[0] if ":" in namespace else "default"


@dataclass
class Entry:
    id: int
    namespace: str
    prompt: str
    prompt_hash: str
    response: dict
    category: str = "default"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None
    hits: int = 0
    last_used: float | None = None

    def expired(self, now: float | None = None) -> bool:
        return self.expires_at is not None and (now or time.time()) >= self.expires_at

    @property
    def tenant(self) -> str:
        return tenant_of(self.namespace)

    def summary(self) -> dict:
        msg = ((self.response.get("choices") or [{}])[0].get("message") or {}).get("content", "")
        return {
            "id": self.id,
            "tenant": self.tenant,
            "category": self.category,
            "prompt": self.prompt,
            "answer_preview": (msg or "")[:200],
            "hits": self.hits,
            "created_at": self.created_at,
            "last_used": self.last_used or self.created_at,
            "expires_at": self.expires_at,
            "tokens": self.prompt_tokens + self.completion_tokens,
        }


def _expiry(ttl: int | None) -> float | None:
    return time.time() + ttl if ttl and ttl > 0 else None


def _match(e: Entry, tenant: str | None, category: str | None) -> bool:
    return (tenant is None or e.tenant == tenant) and (category is None or e.category == category)


class MemoryStore:
    """In-process store. Entries and vectors are kept in parallel lists."""

    def __init__(self, dim: int):
        self.dim = dim
        self._entries: list[Entry] = []
        self._vecs: list[np.ndarray] = []
        self._lock = threading.RLock()
        self._next_id = 1

    def _append(self, e: Entry, v: np.ndarray) -> None:
        self._entries.append(e)
        self._vecs.append(v)

    def add(
        self,
        namespace,
        prompt,
        prompt_hash,
        emb,
        response,
        prompt_tokens=0,
        completion_tokens=0,
        category="default",
        ttl=None,
    ) -> int:
        with self._lock:
            e = Entry(
                self._next_id,
                namespace,
                prompt,
                prompt_hash,
                response,
                category,
                prompt_tokens,
                completion_tokens,
                expires_at=_expiry(ttl),
            )
            self._next_id += 1
            self._append(e, np.asarray(emb, dtype=np.float32))
            return e.id

    def exact(self, namespace, prompt_hash) -> Entry | None:
        with self._lock:
            for e in reversed(self._entries):
                if e.namespace == namespace and e.prompt_hash == prompt_hash and not e.expired():
                    return e
        return None

    def search(self, namespace, emb, k=3) -> list[tuple[Entry, float]]:
        with self._lock:
            idx = [i for i, e in enumerate(self._entries) if e.namespace == namespace]
            if not idx:
                return []
            sims = np.vstack([self._vecs[i] for i in idx]) @ np.asarray(emb, dtype=np.float32)
            now = time.time()
            out = []
            for j in np.argsort(-sims):
                e = self._entries[idx[j]]
                if not e.expired(now):
                    out.append((e, float(sims[j])))
                    if len(out) >= k:
                        break
            return out

    def touch(self, entry_id: int) -> None:
        with self._lock:
            for e in self._entries:
                if e.id == entry_id:
                    e.hits += 1
                    e.last_used = time.time()

    def count(self) -> int:
        with self._lock:
            return sum(1 for e in self._entries if not e.expired())

    def entries(self, limit: int = 50, tenant: str | None = None, category: str | None = None) -> list[Entry]:
        with self._lock:
            out = [e for e in reversed(self._entries) if not e.expired() and _match(e, tenant, category)]
        return out[:limit] if limit else out

    def _remove(self, ids: set[int]) -> int:
        keep = [(e, v) for e, v in zip(self._entries, self._vecs) if e.id not in ids]
        n = len(self._entries) - len(keep)
        self._entries = [e for e, _ in keep]
        self._vecs = [v for _, v in keep]
        return n

    def delete(self, tenant: str | None = None, category: str | None = None) -> int:
        with self._lock:
            return self._remove({e.id for e in self._entries if _match(e, tenant, category)})

    def evict_lru(self, max_entries: int) -> int:
        """Drop expired entries, then least-recently-used ones until at most max_entries remain."""
        if max_entries <= 0:
            return 0
        with self._lock:
            now = time.time()
            ids = {e.id for e in self._entries if e.expired(now)}
            live = sorted((e for e in self._entries if e.id not in ids), key=lambda e: e.last_used or e.created_at)
            extra = len(live) - max_entries
            if extra > 0:
                ids |= {e.id for e in live[:extra]}
            return self._remove(ids) if ids else 0

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._vecs.clear()

    def purge_expired(self) -> int:
        with self._lock:
            now = time.time()
            return self._remove({e.id for e in self._entries if e.expired(now)})

    def close(self) -> None:
        pass


class SQLiteStore(MemoryStore):
    """Persists to SQLite; keeps vectors in RAM for numpy search (fine up to ~1e5 entries)."""

    def __init__(self, path: str, dim: int):
        super().__init__(dim)
        self.path = path
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("""CREATE TABLE IF NOT EXISTS vc_cache (
            id INTEGER PRIMARY KEY, namespace TEXT, prompt TEXT, prompt_hash TEXT, category TEXT,
            embedding BLOB, response TEXT, prompt_tokens INT, completion_tokens INT,
            created_at REAL, expires_at REAL, hits INT DEFAULT 0)""")
        migrate_sqlite(self._db)
        rows = self._db.execute(
            "SELECT id,namespace,prompt,prompt_hash,category,embedding,response,"
            "prompt_tokens,completion_tokens,created_at,expires_at,hits,last_used FROM vc_cache ORDER BY id"
        ).fetchall()
        for row in rows:
            e = Entry(
                row[0],
                row[1],
                row[2],
                row[3],
                json.loads(row[6]),
                row[4],
                row[7],
                row[8],
                row[9],
                row[10],
                row[11],
                row[12],
            )
            self._append(e, np.frombuffer(row[5], dtype=np.float32))
        self._next_id = (rows[-1][0] + 1) if rows else 1

    def add(
        self,
        namespace,
        prompt,
        prompt_hash,
        emb,
        response,
        prompt_tokens=0,
        completion_tokens=0,
        category="default",
        ttl=None,
    ) -> int:
        v = np.asarray(emb, dtype=np.float32)
        exp = _expiry(ttl)
        now = time.time()
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO vc_cache(namespace,prompt,prompt_hash,category,embedding,response,prompt_tokens,"
                "completion_tokens,created_at,expires_at,last_used) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    namespace,
                    prompt,
                    prompt_hash,
                    category,
                    v.tobytes(),
                    json.dumps(response),
                    prompt_tokens,
                    completion_tokens,
                    now,
                    exp,
                    now,
                ),
            )
            self._db.commit()
            e = Entry(
                cur.lastrowid,
                namespace,
                prompt,
                prompt_hash,
                response,
                category,
                prompt_tokens,
                completion_tokens,
                now,
                exp,
                0,
                now,
            )
            self._append(e, v)
            return e.id

    def touch(self, entry_id: int) -> None:
        with self._lock:
            self._db.execute("UPDATE vc_cache SET hits=hits+1, last_used=? WHERE id=?", (time.time(), entry_id))
            self._db.commit()
            super().touch(entry_id)

    def _remove(self, ids: set[int]) -> int:
        if ids:
            self._db.executemany("DELETE FROM vc_cache WHERE id=?", [(i,) for i in ids])
            self._db.commit()
        return super()._remove(ids)

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM vc_cache")
            self._db.commit()
            super().clear()

    def close(self) -> None:
        self._db.close()


SQLITE_MIGRATIONS = [
    (1, "ALTER TABLE vc_cache ADD COLUMN last_used REAL"),
    (2, "CREATE INDEX IF NOT EXISTS vc_cache_hash ON vc_cache(namespace, prompt_hash)"),
]


def migrate_sqlite(db: sqlite3.Connection) -> int:
    """Apply numbered schema migrations once; the applied version lives in PRAGMA user_version."""
    v = db.execute("PRAGMA user_version").fetchone()[0]
    for n, sql in SQLITE_MIGRATIONS:
        if n > v:
            try:
                db.execute(sql)
            except sqlite3.OperationalError as ex:  # column already exists on hand-migrated DBs
                if "duplicate column" not in str(ex):
                    raise
            db.execute(f"PRAGMA user_version = {n}")
            v = n
    db.commit()
    return v


class PgVectorStore:
    def __init__(self, dsn: str, dim: int, table: str = "vc_cache"):
        from pgvector.psycopg import register_vector
        from psycopg_pool import ConnectionPool

        if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
            raise ValueError("invalid table name")
        self.dim, self.table = dim, f"{table}_{dim}"  # one table per embedding size
        with __import__("psycopg").connect(dsn, autocommit=True) as c:
            c.execute("CREATE EXTENSION IF NOT EXISTS vector")

        def _configure(conn):
            register_vector(conn)
            conn.execute("SET hnsw.iterative_scan = relaxed_order")  # pgvector >= 0.8; filtered HNSW
            conn.commit()

        self.pool = ConnectionPool(dsn, min_size=1, max_size=8, configure=_configure, open=True)
        with self.pool.connection() as c:
            c.execute(f"""CREATE TABLE IF NOT EXISTS {self.table} (
                id BIGSERIAL PRIMARY KEY, namespace TEXT NOT NULL, prompt TEXT NOT NULL,
                prompt_hash TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'default',
                embedding vector({dim}) NOT NULL, response JSONB NOT NULL,
                prompt_tokens INT DEFAULT 0, completion_tokens INT DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT now(), expires_at TIMESTAMPTZ, hits INT DEFAULT 0)""")
            c.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} USING hnsw (embedding vector_cosine_ops)"
            )
            c.execute(f"CREATE INDEX IF NOT EXISTS {self.table}_hash ON {self.table} (namespace, prompt_hash)")
            self.schema_version = migrate_pg(c, self.table)

    _COLS = (
        "id, namespace, prompt, prompt_hash, response, category, prompt_tokens, completion_tokens, "
        "extract(epoch from created_at), extract(epoch from expires_at), hits, extract(epoch from last_used)"
    )
    _N = 12

    @staticmethod
    def _entry(r) -> Entry:
        return Entry(
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
            r[5],
            r[6],
            r[7],
            float(r[8]),
            float(r[9]) if r[9] is not None else None,
            r[10],
            float(r[11]) if r[11] is not None else None,
        )

    def add(
        self,
        namespace,
        prompt,
        prompt_hash,
        emb,
        response,
        prompt_tokens=0,
        completion_tokens=0,
        category="default",
        ttl=None,
    ) -> int:
        from psycopg.types.json import Jsonb

        with self.pool.connection() as c:
            r = c.execute(
                f"INSERT INTO {self.table}(namespace,prompt,prompt_hash,category,embedding,response,prompt_tokens,"
                "completion_tokens,expires_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,"
                "CASE WHEN %s::int > 0 THEN now() + make_interval(secs => %s::int) END) RETURNING id",
                (
                    namespace,
                    prompt,
                    prompt_hash,
                    category,
                    np.asarray(emb, dtype=np.float32),
                    Jsonb(response),
                    prompt_tokens,
                    completion_tokens,
                    ttl or 0,
                    ttl or 0,
                ),
            ).fetchone()
            return int(r[0])

    def exact(self, namespace, prompt_hash) -> Entry | None:
        with self.pool.connection() as c:
            r = c.execute(
                f"SELECT {self._COLS} FROM {self.table} WHERE namespace=%s AND prompt_hash=%s "
                "AND (expires_at IS NULL OR expires_at > now()) ORDER BY id DESC LIMIT 1",
                (namespace, prompt_hash),
            ).fetchone()
            return self._entry(r) if r else None

    def search(self, namespace, emb, k=3) -> list[tuple[Entry, float]]:
        with self.pool.connection() as c:
            rows = c.execute(
                f"SELECT {self._COLS}, 1 - (embedding <=> %s) AS sim FROM {self.table} "
                "WHERE namespace=%s AND (expires_at IS NULL OR expires_at > now()) "
                "ORDER BY embedding <=> %s LIMIT %s",
                (np.asarray(emb, dtype=np.float32), namespace, np.asarray(emb, dtype=np.float32), k),
            ).fetchall()
            return [(self._entry(r[: self._N]), float(r[self._N])) for r in rows]

    def touch(self, entry_id: int) -> None:
        with self.pool.connection() as c:
            c.execute(f"UPDATE {self.table} SET hits = hits + 1, last_used = now() WHERE id=%s", (entry_id,))

    @staticmethod
    def _where(tenant, category) -> tuple[str, list]:
        sql, args = ["(expires_at IS NULL OR expires_at > now())"], []
        if tenant is not None:
            if tenant == "default":
                sql.append("(namespace NOT LIKE '%%:%%' OR namespace LIKE 'default:%%')")
            else:
                sql.append("namespace LIKE %s")
                args.append(tenant.replace("_", r"\_").replace("%", r"\%") + ":%")
        if category is not None:
            sql.append("category = %s")
            args.append(category)
        return " AND ".join(sql), args

    def entries(self, limit: int = 50, tenant: str | None = None, category: str | None = None) -> list[Entry]:
        w, args = self._where(tenant, category)
        lim = "LIMIT %s" if limit else ""
        with self.pool.connection() as c:
            rows = c.execute(
                f"SELECT {self._COLS} FROM {self.table} WHERE {w} ORDER BY id DESC {lim}",
                (*args, *([limit] if limit else [])),
            ).fetchall()
        return [self._entry(r) for r in rows]

    def delete(self, tenant: str | None = None, category: str | None = None) -> int:
        w, args = self._where(tenant, category)
        w = w.replace("(expires_at IS NULL OR expires_at > now())", "TRUE", 1)
        with self.pool.connection() as c:
            return c.execute(f"DELETE FROM {self.table} WHERE {w}", args).rowcount

    def evict_lru(self, max_entries: int) -> int:
        if max_entries <= 0:
            return 0
        with self.pool.connection() as c:
            n = c.execute(f"DELETE FROM {self.table} WHERE expires_at <= now()").rowcount
            n += c.execute(
                f"DELETE FROM {self.table} WHERE id IN (SELECT id FROM {self.table} "
                "ORDER BY coalesce(last_used, created_at) ASC "
                f"LIMIT greatest((SELECT count(*) FROM {self.table}) - %s, 0))",
                (max_entries,),
            ).rowcount
            return n

    def count(self) -> int:
        with self.pool.connection() as c:
            return int(
                c.execute(
                    f"SELECT count(*) FROM {self.table} WHERE expires_at IS NULL OR expires_at > now()"
                ).fetchone()[0]
            )

    def purge_expired(self) -> int:
        with self.pool.connection() as c:
            return c.execute(f"DELETE FROM {self.table} WHERE expires_at <= now()").rowcount

    def clear(self) -> None:
        with self.pool.connection() as c:
            c.execute(f"TRUNCATE {self.table}")

    def close(self) -> None:
        self.pool.close()


PG_MIGRATIONS = [
    (1, "ALTER TABLE {t} ADD COLUMN IF NOT EXISTS last_used TIMESTAMPTZ DEFAULT now()"),
    (2, "CREATE INDEX IF NOT EXISTS {t}_lru ON {t} (coalesce(last_used, created_at))"),
    (3, "CREATE INDEX IF NOT EXISTS {t}_cat ON {t} (category)"),
]


def migrate_pg(conn, table: str) -> int:
    """Numbered, idempotent migrations recorded in vc_schema_migrations (one row per table+version)."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS vc_schema_migrations (tbl TEXT, version INT, applied_at TIMESTAMPTZ DEFAULT now(), "
        "PRIMARY KEY (tbl, version))"
    )
    done = {r[0] for r in conn.execute("SELECT version FROM vc_schema_migrations WHERE tbl=%s", (table,)).fetchall()}
    for n, sql in PG_MIGRATIONS:
        if n not in done:
            conn.execute(sql.format(t=table))
            conn.execute("INSERT INTO vc_schema_migrations(tbl, version) VALUES (%s, %s)", (table, n))
    return max([n for n, _ in PG_MIGRATIONS] + list(done))


def make_store(database_url: str, dim: int, table: str = "vc_cache"):
    """postgresql://...  -> pgvector;  sqlite:///path.db -> SQLite;  memory:// -> in-memory."""
    if database_url.startswith(("postgresql://", "postgres://")):
        return PgVectorStore(database_url, dim, table)
    if database_url.startswith("sqlite:///"):
        return SQLiteStore(database_url[len("sqlite:///") :], dim)
    if database_url.startswith("memory://"):
        return MemoryStore(dim)
    raise ValueError(f"unsupported DATABASE_URL scheme: {database_url}")
