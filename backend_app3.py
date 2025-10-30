import os, re, json, logging, traceback, requests, hashlib, pathlib, threading, random, time
from datetime import datetime
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import ProgrammingError

import faiss
import uvicorn

# ───────────────────────── Logging ─────────────────────────
def setup_loggers():
    load_dotenv()
    log_dir = os.getenv("LOG_DIR", "logs")
    os.makedirs(log_dir, exist_ok=True)

    def mk_logger(name, filename):
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        if not lg.handlers:
            fh = logging.FileHandler(os.path.join(log_dir, filename), encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
            lg.addHandler(fh)
        return lg

    app_logger    = mk_logger("app_logger",    "app.log")
    query_logger  = mk_logger("query_logger",  "query.log")
    prompt_logger = mk_logger("prompt_logger", "prompt.log")
    return app_logger, query_logger, prompt_logger

app_logger, query_logger, prompt_logger = setup_loggers()

# ───────────────────────── FastAPI ─────────────────────────
app = FastAPI(title="Postgres NLP→SQL (Gemini REST + Hybrid Retrieval)", version="5.1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ───────────────────────── Models ─────────────────────────
class QueryRequest(BaseModel):
    query: str
    customer_id: Optional[str] = ""

class ErrorResponse(BaseModel):
    detail: str
    error_type: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

# ───────────────────────── Config ─────────────────────────
class Config:
    def __init__(self) -> None:
        load_dotenv()

        self.db_url = os.getenv("DATABASE_URL", "")
        if self.db_url and self.db_url.startswith("postgresql://"):
            self.db_url = self.db_url.replace("postgresql://", "postgresql+psycopg://", 1)

        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.base_url = (os.getenv("GENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")).rstrip("/")

        self.gen_model = (os.getenv("GEN_MODEL", "gemini-2.0-flash") or "").split("/")[-1]
        self.embedding_model = (os.getenv("EMBEDDING_MODEL", "text-embedding-004") or "").split("/")[-1]

        self.metadata_sql = os.getenv(
            "METADATA_SQL",
            "SELECT table_name, table_description, column_name, column_description FROM metadata",
        )

        self.embedding_dim = int(os.getenv("EMBEDDING_DIM", "768"))
        self.top_k = int(os.getenv("TOP_K", "3"))
        self.embed_on_startup = os.getenv("EMBED_ON_STARTUP", "0") == "1"

        self.log_schema_limit = int(os.getenv("LOG_SCHEMA_LIMIT", "4000"))
        self.log_prompt_limit = int(os.getenv("LOG_PROMPT_LIMIT", "8000"))
        self.log_full_prompt  = os.getenv("LOG_FULL_PROMPT", "1") == "1"

        self.search_multiplier = int(os.getenv("RETRIEVAL_MULTIPLIER", "6"))
        self.mmr_lambda = float(os.getenv("MMR_LAMBDA", "0.6"))  # Increased for diversity
        self.lexical_filter = os.getenv("LEXICAL_FILTER", "1") == "1"
        self.rank_alpha = float(os.getenv("RANK_ALPHA", "0.6"))   # Reduced semantic weight
        self.rank_beta  = float(os.getenv("RANK_BETA",  "0.25"))  # Increased lexical name
        self.rank_gamma = float(os.getenv("RANK_GAMMA", "0.15"))  # Increased column match

        self.use_embed_cache = os.getenv("EMBED_CACHE", "1") == "1"
        self.embed_cache_dir = os.getenv("EMBED_CACHE_DIR", "cache")
        pathlib.Path(self.embed_cache_dir).mkdir(parents=True, exist_ok=True)

        self.genai_max_rps       = float(os.getenv("GENAI_MAX_RPS", "1.2"))
        self.genai_burst         = int(os.getenv("GENAI_BURST", "3"))
        self.genai_retries       = int(os.getenv("GENAI_RETRIES", "6"))
        self.genai_backoff_base  = float(os.getenv("GENAI_BACKOFF_BASE", "0.6"))
        self.genai_timeout       = float(os.getenv("GENAI_TIMEOUT", "60"))

        missing = []
        if not self.db_url: missing.append("DATABASE_URL")
        if not self.gemini_api_key: missing.append("GEMINI_API_KEY")
        if missing:
            raise ValueError(f"Missing env vars: {', '.join(missing)}")

# ───────────────────────── Helpers ─────────────────────────
def _truncate(label: str, text: str, limit: int, log_full: bool):
    if log_full or len(text) <= limit:
        return text
    return text[:limit] + f"\n... [TRUNCATED {label}: {len(text)-limit} chars omitted]"

import re as _re
def _tokenize(s: str) -> set:
    return set(_re.findall(r"[a-z0-9]+", s.lower()))

def _singularize(word: str) -> str:
    if word.endswith("ies"): return word[:-3] + "y"
    if word.endswith("ses"): return word[:-2]
    if word.endswith("s") and not word.endswith("ss"): return word[:-1]
    return word

def _name_aliases(table: str) -> List[str]:
    t = table.split(".")[-1]
    base = t.replace("_", " ")
    toks = base.split()
    forms = {t, base}
    s_tokens = " ".join(_singularize(w) for w in toks)
    forms.add(s_tokens)
    forms.add(s_tokens.replace(" ", "_"))
    forms.add(base.replace(" ", "_"))
    return list(forms)

def _mmr_select(table_scores: Dict[str, float],
                table_vecs: Dict[str, np.ndarray],
                qv: np.ndarray,
                k: int,
                lam: float) -> List[str]:
    selected: List[str] = []
    candidates = set(table_scores.keys())
    def cos(a, b):
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-12
        return float(np.dot(a, b) / denom)
    while candidates and len(selected) < k:
        best, best_score = None, -1e9
        for t in candidates:
            relevance = cos(table_vecs[t], qv[0])
            diversity = 0.0 if not selected else max(cos(table_vecs[t], table_vecs[s]) for s in selected)
            mmr = lam * relevance - (1 - lam) * diversity
            if mmr > best_score:
                best, best_score = t, mmr
        selected.append(best); candidates.remove(best)
    return selected

def _fingerprint_metadata(rows: List[Tuple[str, str, str, str]]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

# ───────────────────────── DB ─────────────────────────
class DatabaseManager:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.engine: Engine = create_engine(self.cfg.db_url, pool_pre_ping=True)
        with self.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        app_logger.info("Connected to Postgres successfully.")

    def execute_query(self, query: str) -> pd.DataFrame:
        app_logger.info(f"Executing SQL: {query}")
        with self.engine.connect() as conn:
            return pd.read_sql_query(sql=text(query), con=conn)

    def _catalog_metadata_sql(self) -> str:
        return """
        SELECT
          c.table_schema || '.' || c.table_name AS table_name,
          obj_description(('"' || c.table_schema || '"."' || c.table_name || '"')::regclass) AS table_description,
          c.column_name,
          col_description(('"' || c.table_schema || '"."' || c.table_name || '"')::regclass, c.ordinal_position) AS column_description
        FROM information_schema.columns c
        WHERE c.table_schema NOT IN ('pg_catalog','information_schema')
        ORDER BY c.table_schema, c.table_name, c.ordinal_position;
        """

    def load_metadata_rows(self) -> List[Tuple[str, str, str, str]]:
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(text(self.cfg.metadata_sql)).fetchall()
            if rows:
                app_logger.info("Loaded metadata via METADATA_SQL.")
                return [(r[0] or "", r[1] or "", r[2] or "", r[3] or "") for r in rows]
        except ProgrammingError as e:
            app_logger.warning(f"METADATA_SQL failed: {e}. Falling back to catalogs.")
        except Exception as e:
            app_logger.warning(f"METADATA_SQL error: {e}. Falling back to catalogs.")
        with self.engine.connect() as conn:
            rows = conn.execute(text(self._catalog_metadata_sql())).fetchall()
        if not rows:
            raise RuntimeError("No metadata found. Ensure user tables exist.")
        app_logger.info("Derived metadata from catalogs.")
        return [(r[0] or "", r[1] or "", r[2] or "", r[3] or "") for r in rows]

# ───────────────────────── Gemini REST client ─────────────────────────
class TokenBucket:
    def __init__(self, rate_per_sec: float, burst: int):
        self.rate = max(0.1, rate_per_sec)
        self.capacity = max(1, burst)
        self.tokens = self.capacity
        self.lock = threading.Lock()
        self.last = time.monotonic()

    def take(self) -> bool:
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens >= 1.0:
                self.tokens -= 1.0
                return True
            return False

    def wait(self):
        while not self.take():
            time.sleep(1.0 / self.rate)

class GeminiREST:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "X-goog-api-key": self.cfg.gemini_api_key,
        })
        self.timeout = self.cfg.genai_timeout

        self.bucket = TokenBucket(rate_per_sec=self.cfg.genai_max_rps, burst=self.cfg.genai_burst)

        self.stats = {
            "calls_total": 0,
            "calls_ok": 0,
            "calls_retry": 0,
            "calls_429": 0,
            "calls_5xx": 0,
            "calls_fail": 0,
        }

    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.cfg.base_url}/models/{path}"
        attempts = self.cfg.genai_retries
        base = self.cfg.genai_backoff_base

        for i in range(attempts):
            self.bucket.wait()
            self.stats["calls_total"] += 1
            try:
                r = self.session.post(url, data=json.dumps(payload), timeout=self.timeout)
                try:
                    data = r.json()
                except Exception:
                    data = {}

                if r.status_code == 200 and "error" not in data:
                    self.stats["calls_ok"] += 1
                    return data

                status = r.status_code
                msg = (data.get("error", {}) or {}).get("message") or r.text
                retryable = status in (429, 500, 502, 503, 504)

                if status == 429:
                    self.stats["calls_429"] += 1
                elif status >= 500:
                    self.stats["calls_5xx"] += 1

                if retryable and i < attempts - 1:
                    sleep = (base * (2 ** i)) + random.uniform(0, 0.3)
                    self.stats["calls_retry"] += 1
                    app_logger.warning(f"Gemini {status}, retry {i+1}/{attempts} in {sleep:.2f}s: {msg[:140]}")
                    time.sleep(sleep)
                    continue

                self.stats["calls_fail"] += 1
                app_logger.error(f"Gemini error {status} on {url}: {msg}")
                raise HTTPException(status_code=502, detail=f"Gemini error: {msg}")

            except requests.RequestException as e:
                if i < attempts - 1:
                    sleep = (base * (2 ** i)) + random.uniform(0, 0.3)
                    self.stats["calls_retry"] += 1
                    app_logger.warning(f"Gemini request exception, retry {i+1}/{attempts} in {sleep:.2f}s: {e}")
                    time.sleep(sleep)
                    continue
                self.stats["calls_fail"] += 1
                raise HTTPException(status_code=502, detail=f"Gemini request failed: {e}")

        self.stats["calls_fail"] += 1
        raise HTTPException(status_code=502, detail="Gemini error: retries exhausted")

    def embed_many(self, texts: List[str], task_type: str = "SEMANTIC_SIMILARITY", out_dim: int = 768) -> np.ndarray:
        vecs = []
        for t in texts:
            payload = {
                "model": f"models/{self.cfg.embedding_model}",
                "content": {"parts": [{"text": t}]},
                "taskType": task_type,
                "outputDimensionality": out_dim,
            }
            data = self._post(f"{self.cfg.embedding_model}:embedContent", payload)
            emb = data.get("embedding", {}).get("values")
            if not emb:
                raise HTTPException(status_code=502, detail="Gemini embedContent returned no vectors")
            vecs.append(np.array(emb, dtype=np.float32))
        return np.stack(vecs, axis=0)

    def generate_text(self, prompt: str) -> str:
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        data = self._post(f"{self.cfg.gen_model}:generateContent", payload)
        text_parts = []
        candidates = data.get("candidates") or []
        if candidates:
            parts = (((candidates[0] or {}).get("content") or {}).get("parts")) or []
            for p in parts:
                if "text" in p:
                    text_parts.append(p["text"])
        return "".join(text_parts).strip()

# ───────────────────────── EmbeddingManager ─────────────────────────
class EmbeddingManager:
    def __init__(self, db: DatabaseManager, cfg: Config, gem: GeminiREST) -> None:
        self.db  = db
        self.cfg = cfg
        self.gem = gem

        self.index: faiss.IndexFlatIP | None = None
        self.item_vecs: np.ndarray | None = None
        self.items: List[Dict] = []

        self.table_map: Dict[str, List[str]] = {}
        self.table_desc: Dict[str, str] = {}
        self.col_desc: Dict[Tuple[str, str], str] = {}

        self.emb_texts: List[str] = []
        self.table_refs: List[str] = []

        self.table_name_tokens: Dict[str, set] = {}
        self.table_column_tokens: Dict[str, set] = {}
        self.token_df: Dict[str, int] = {}
        self.token_idf: Dict[str, float] = {}

        self._load_and_index()

    def _build_lexical_space(self) -> None:
        for t in self.table_map.keys():
            name_tok = set()
            for alias in _name_aliases(t):
                name_tok |= _tokenize(alias)
            name_tok |= _tokenize(self.table_desc.get(t, ""))

            col_tok = set()
            for c in self.table_map.get(t, []):
                col_tok |= _tokenize(c)
                col_tok |= _tokenize(self.col_desc.get((t, c), ""))

            self.table_name_tokens[t] = name_tok
            self.table_column_tokens[t] = col_tok

        df: Dict[str, int] = {}
        for t in self.table_map.keys():
            seen = set()
            seen |= self.table_name_tokens[t]
            seen |= self.table_column_tokens[t]
            for tok in seen:
                df[tok] = df.get(tok, 0) + 1

        self.token_df = df
        N = max(1, len(self.table_map))
        self.token_idf = {tok: float(np.log(1.0 + N / (1.0 + dfv))) for tok, dfv in df.items()}

    def _load_and_index(self) -> None:
        rows = self.db.load_metadata_rows()
        fp = hashlib.sha256(json.dumps(rows, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
        cache_base   = os.path.join(self.cfg.embed_cache_dir, fp)
        index_path   = cache_base + ".faiss"
        meta_path    = cache_base + ".json"
        vectors_path = cache_base + ".npy"

        if self.cfg.use_embed_cache and os.path.exists(index_path) and os.path.exists(meta_path) and os.path.exists(vectors_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.table_map  = {k: list(v) for k, v in meta["table_map"].items()}
                self.table_desc = meta["table_desc"]
                self.col_desc   = {tuple(k.split("|", 1)): v for k, v in meta["col_desc"].items()}
                self.items      = meta["items"]
                self.emb_texts  = meta["emb_texts"]
                self.table_refs = meta["table_refs"]
                self.item_vecs  = np.load(vectors_path)
                self.index      = faiss.read_index(index_path)
                self._build_lexical_space()
                app_logger.info(f"Loaded FAISS index from cache: {index_path}")
                return
            except Exception as e:
                app_logger.warning(f"Failed to load embedding cache, rebuilding. Reason: {e}")

        seen_tables: set = set()
        for table, tdesc, col, cdesc in rows:
            if table not in seen_tables:
                seen_tables.add(table)
                self.items.append({"type": "table", "table": table, "column": None,
                                   "text": f"{table} [table] {tdesc or ''}"})
                for alias in _name_aliases(table):
                    self.items.append({"type": "alias", "table": table, "column": None,
                                       "text": f"{alias} [table-alias] of {table}"})
                self.table_map.setdefault(table, [])
                self.table_desc.setdefault(table, tdesc or "")

        for table, tdesc, col, cdesc in rows:
            self.table_map.setdefault(table, []).append(col)
            self.table_desc.setdefault(table, tdesc or "")
            self.col_desc[(table, col)] = cdesc or ""
            self.items.append({"type": "column", "table": table, "column": col,
                               "text": f"{col} [column] {cdesc or ''} [table: {table}]"})

        texts = [it["text"] for it in self.items]
        vectors = self.gem.embed_many(texts, out_dim=self.cfg.embedding_dim)
        faiss.normalize_L2(vectors)
        self.item_vecs = vectors

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

        self.emb_texts = texts
        self.table_refs = [it["table"] for it in self.items]
        app_logger.info(f"FAISS index built with {vectors.shape[0]} entries (tables+aliases+columns), dim={vectors.shape[1]}")

        self._build_lexical_space()

        if self.cfg.use_embed_cache:
            try:
                meta = {
                    "table_map": self.table_map,
                    "table_desc": self.table_desc,
                    "col_desc": {"|".join(k): v for k, v in self.col_desc.items()},
                    "items": self.items,
                    "emb_texts": self.emb_texts,
                    "table_refs": self.table_refs,
                    "embedding_dim": self.cfg.embedding_dim,
                }
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False)
                np.save(vectors_path, self.item_vecs)
                faiss.write_index(self.index, index_path)
                app_logger.info(f"Saved FAISS cache: {index_path} / {meta_path} / {vectors_path}")
            except Exception as e:
                app_logger.warning(f"Failed to save embedding cache: {e}")

    @staticmethod
    def _minmax(d: Dict[str, float]) -> Dict[str, float]:
        if not d:
            return {}
        vals = list(d.values())
        lo, hi = min(vals), max(vals)
        if hi <= lo:
            return {k: 0.0 for k in d}
        return {k: (v - lo) / (hi - lo) for k, v in d.items()}

    def get_top_tables(self, user_query: str) -> List[str]:
        if not self.index or self.item_vecs is None:
            raise RuntimeError("Index not initialized")

        q = user_query.strip()
        if not q:
            return []

        q_vec = self.gem.embed_many([q], out_dim=self.cfg.embedding_dim)
        faiss.normalize_L2(q_vec)

        Kitems = max(10, self.cfg.top_k * self.cfg.search_multiplier)
        scores, idx = self.index.search(q_vec, Kitems)

        table_sem_max: Dict[str, float] = {}
        table_hits: Dict[str, int] = {}
        table_vecs_accum: Dict[str, List[np.ndarray]] = {}

        for rank, item_idx in enumerate(idx[0]):
            table = self.table_refs[item_idx]
            sim = float(scores[0][rank])
            if table not in table_sem_max or sim > table_sem_max[table]:
                table_sem_max[table] = sim
            table_hits[table] = table_hits.get(table, 0) + 1
            table_vecs_accum.setdefault(table, []).append(self.item_vecs[item_idx])

        if not table_sem_max:
            return []

        q_tokens = _tokenize(q)
        def idf_sum(tokens: set) -> float:
            return float(sum(self.token_idf.get(t, 0.0) for t in tokens))

        lex_name_raw: Dict[str, float] = {}
        lex_cols_raw: Dict[str, float] = {}
        for t in table_sem_max.keys():
            ov_name = q_tokens & self.table_name_tokens.get(t, set())
            ov_cols = q_tokens & self.table_column_tokens.get(t, set())
            lex_name_raw[t] = idf_sum(ov_name)
            lex_cols_raw[t] = idf_sum(ov_cols)

        lex_name = self._minmax(lex_name_raw)
        lex_cols = self._minmax(lex_cols_raw)

        final_scores: Dict[str, float] = {}
        for t, sem in table_sem_max.items():
            sem01 = (sem + 1.0) / 2.0
            s = (self.cfg.rank_alpha * sem01
                 + self.cfg.rank_beta  * lex_name.get(t, 0.0)
                 + self.cfg.rank_gamma * lex_cols.get(t, 0.0))
            final_scores[t] = s

        table_vecs = {}
        for t, vecs in table_vecs_accum.items():
            if t not in final_scores:
                continue
            v = np.mean(np.stack(vecs, axis=0), axis=0)
            n = np.linalg.norm(v)
            table_vecs[t] = v / (n if n else 1.0)

        ranked = sorted(final_scores.keys(), key=lambda t: final_scores[t], reverse=True)
        top_log = []
        for t in ranked[:max(self.cfg.top_k*3, 10)]:
            sem01 = (table_sem_max[t] + 1.0) / 2.0
            top_log.append(f"{t}: hybrid={final_scores[t]:.3f} semMax={sem01:.3f} "
                           f"lexName={lex_name.get(t,0):.3f} lexCols={lex_cols.get(t,0):.3f} hits={table_hits.get(t,0)}")
        app_logger.info("Retrieval candidates (hybrid): " + " | ".join(top_log))

        selected = _mmr_select({t: final_scores[t] for t in ranked}, table_vecs, q_vec, self.cfg.top_k, self.cfg.mmr_lambda)
        return selected

    def get_table_schemas(self, tables: List[str]) -> str:
        schema = {"tables": []}
        for t in tables:
            cols = []
            for c in self.table_map.get(t, []):
                cols.append({"column_name": c, "column_description": self.col_desc.get((t, c), "")})
            schema["tables"].append({
                "table_name": t,
                "table_description": self.table_desc.get(t, ""),
                "schema": cols,
            })
        return json.dumps(schema, indent=2)

# ───────────────────────── LLM Orchestration ─────────────────────────
class LanguageModelClient:
    def __init__(self, cfg: Config, gem: GeminiREST) -> None:
        self.cfg = cfg
        self.gem = gem
        self._cache: Dict[str, str] = {}

    def prompt(self, schemas: str, nlq: str, cust_id: Optional[str]) -> str:
        cust_line = f"(customer_id = {cust_id})" if cust_id else ""
        return f"""
You are an expert **PostgreSQL** SQL generator for a Neon-hosted database.

STRICT RESPONSE FORMAT:
SQLQuery:
<single complete SQL statement ending with a semicolon>
Reasoning:
<one short line>

CRITICAL RULES - ALIAS USAGE:
❌ NEVER WRITE: public.e.column_name or public.c.column_name
✅ ALWAYS WRITE: e.column_name or c.column_name
- Once you define an alias (AS e, AS c), ONLY use the alias name
- Never qualify aliases with schema prefix
- Schema prefix (public.) is ONLY for table names in FROM/JOIN clauses

CORRECT EXAMPLES:
✅ FROM public.course AS c ... SELECT c.course_id
✅ JOIN public.enrollment AS e ON c.course_id = e.course_id ... COUNT(e.enrollment_id)
❌ SELECT public.c.course_id (WRONG - alias cannot have schema prefix)
❌ COUNT(public.e.enrollment_id) (WRONG - alias cannot have schema prefix)

SQL GENERATION RULES:

1. **JOIN Strategy Framework**:
   
   A. Relationship Types (identify from schema):
      - ONE-TO-MANY parent→child: Use LEFT JOIN when counting/listing children per parent
        Example: "departments with course count" → department LEFT JOIN course
      - MANY-TO-ONE child→parent: Use INNER JOIN when filtering by parent properties
        Example: "courses in CS department" → course INNER JOIN department WHERE dept_name='CS'
      - BRIDGE/MULTI-HOP: Chain joins following foreign key relationships
        Example: "student exam scores" → student → examresult → exam → course
   
   B. JOIN Type Decision Logic:
      - Query says "for each", "per", "all X with their Y count" → LEFT JOIN (preserve zero counts)
      - Query says "in", "with", "who have", "that contain" → INNER JOIN (filter only matches)
      - Aggregating children → LEFT JOIN on parent
      - Filtering by child property → INNER JOIN
   
   C. Multi-Table Path Selection:
      - Always use SHORTEST join path between entities
      - Follow foreign key relationships directly
      - Avoid unnecessary intermediate tables

2. **ORDER BY Determinism Rules**:
   
   MANDATORY: Always include at least 2 columns in ORDER BY for deterministic results
   
   Standard Patterns:
   - Ranking queries: ORDER BY aggregate_column DESC, name_column ASC
   - Count queries: ORDER BY count_alias DESC, identifier ASC, name ASC
   - Alphabetical: ORDER BY name ASC, identifier ASC
   - Date-based: ORDER BY date_column DESC NULLS LAST, name ASC
   - Multi-level: ORDER BY year DESC, semester ASC, name ASC
   
   Tie-Breaker Rules:
   - After any COUNT/SUM/AVG → add name alphabetically
   - After numeric metric → add identifier then name
   - After date → add name for same-day stability
   - Always ensure reproducible ordering

3. **Aggregate Counting Best Practices**:
   - Always count PRIMARY KEY columns, not *
   - Use COUNT(DISTINCT col) when joining creates duplicates
   - Pattern: COUNT(table_alias.primary_key_column)
   - Examples:
     * enrollment → COUNT(e.enrollment_id)
     * exam → COUNT(ex.exam_id)
     * bookborrow → COUNT(bb.borrow_id)

4. **GROUP BY Requirements**:
   - ALL non-aggregated SELECT columns MUST be in GROUP BY
   - Use actual column names (not aliases) in GROUP BY
   - Order: primary identifiers first, then descriptive columns
   - Pattern: GROUP BY t.id, t.name, t.description

5. **Zero-Count Preservation Pattern**:
   When query implies "including those with zero":
   - Use LEFT JOIN from parent to child
   - COUNT will return 0 for unmatched parents
   - Example: "courses with enrollment count" → course LEFT JOIN enrollment

6. **LIMIT Usage**:
   - Only add LIMIT when query explicitly says: "top N", "first N", "X records"
   - Otherwise omit LIMIT (return all matching records)

7. **Required Identifiers**:
   Always include IDs with names for clarity:
   - Tables with entities: SELECT id, name, ...
   - Avoid SELECT name only without identifier

8. **Time/Date Handling**:
   - Current date: CURRENT_DATE or NOW()
   - Date literals: DATE '2000-01-01'
   - Time literals: TIME '13:00:00'
   - Intervals: INTERVAL '30 days'
   - Extraction: EXTRACT(YEAR FROM date_column)
   - Truncation: DATE_TRUNC('month', date_column)

9. **DISTINCT Usage**:
   - COUNT(DISTINCT col): counting unique values across joins
   - DISTINCT in SELECT: eliminating duplicate result rows

10. **Schema Consistency**:
    - Use schema.table in FROM/JOIN clauses
    - Use ONLY alias thereafter in SELECT, WHERE, GROUP BY, ORDER BY

LEARNED STRUCTURAL PATTERNS:

Pattern A - Counting with Zero Preservation:

SELECT 
  parent.id,
  parent.name,
  COUNT(child.id) AS count_children
FROM schema.parent AS parent
LEFT JOIN schema.child AS child ON child.parent_id = parent.id
GROUP BY parent.id, parent.name
ORDER BY count_children DESC, parent.name ASC;


Pattern B - Multi-Level Aggregation (3+ tables):

SELECT 
  t1.id,
  t1.name,
  AVG(t3.metric)::numeric(10,2) AS avg_metric
FROM schema.table1 AS t1
JOIN schema.table2 AS t2 ON t2.fk_t1 = t1.id
JOIN schema.table3 AS t3 ON t3.fk_t2 = t2.id
GROUP BY t1.id, t1.name
ORDER BY avg_metric DESC, t1.name ASC;


Pattern C - Finding "Never/None" Relationships:

SELECT 
  entity.id,
  entity.name
FROM schema.entity AS entity
LEFT JOIN schema.related AS related ON related.entity_id = entity.id
WHERE related.id IS NULL
ORDER BY entity.name, entity.id;


Pattern D - Distinct Count Across Multiple Joins:

SELECT 
  parent.id,
  parent.name,
  COUNT(DISTINCT child.id) AS unique_children
FROM schema.parent AS parent
LEFT JOIN schema.bridge AS bridge ON bridge.parent_id = parent.id
LEFT JOIN schema.child AS child ON child.bridge_id = bridge.id
GROUP BY parent.id, parent.name
ORDER BY unique_children DESC, parent.name ASC;


Pattern E - Top N with Deterministic Ordering:

SELECT 
  entity.id,
  entity.name,
  COUNT(related.id) AS metric
FROM schema.entity AS entity
LEFT JOIN schema.related AS related ON related.entity_id = entity.id
GROUP BY entity.id, entity.name
ORDER BY metric DESC, entity.name ASC
LIMIT N;


Pattern F - Current Year/Time Filtering:

SELECT 
  entity.id,
  entity.name,
  COUNT(event.id) AS events_this_year
FROM schema.entity AS entity
LEFT JOIN schema.event AS event 
  ON event.entity_id = entity.id 
  AND EXTRACT(YEAR FROM event.date) = EXTRACT(YEAR FROM CURRENT_DATE)
GROUP BY entity.id, entity.name
ORDER BY events_this_year DESC, entity.name ASC;


SELF-CHECK BEFORE RESPONDING (mental checklist):
☑ Used ONLY alias names (not schema.alias.column)?
☑ All non-aggregated SELECT columns in GROUP BY?
☑ Counted primary key columns?
☑ Used LEFT JOIN to preserve zeros when needed?
☑ Added deterministic ORDER BY (2+ columns)?
☑ Included IDs with names in SELECT?
☑ Used shortest join path?
☑ Added LIMIT only if query explicitly requests it?

User Query {cust_line}: {nlq}

Database Schema (JSON):
{schemas}

Generate the SQL following ALL rules and patterns above.
""".strip()

    def generate(self, prompt: str) -> str:
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if key in self._cache:
            return self._cache[key]
        txt = self.gem.generate_text(prompt)
        self._cache[key] = txt
        return txt

# ───────────────────────── App ─────────────────────────
class TableQueryApp:
    def __init__(self) -> None:
        self.cfg = Config()
        self.db  = DatabaseManager(self.cfg)
        self.gem = GeminiREST(self.cfg)
        self.embed: Optional[EmbeddingManager] = None
        self.lm   = LanguageModelClient(self.cfg, self.gem)
        if self.cfg.embed_on_startup:
            try:
                self.embed = EmbeddingManager(self.db, self.cfg, self.gem)
            except Exception as e:
                app_logger.warning(f"Embedding build on startup failed: {e}. Will build lazily.")

    def ensure_index(self):
        if self.embed is None:
            self.embed = EmbeddingManager(self.db, self.cfg, self.gem)

    def _extract_sql_and_reasoning(self, lm_text: str) -> Tuple[str, str]:
        sql_match = re.search(r"SQLQuery:\s*(.*?)(?:Reasoning:|$)", lm_text, re.DOTALL | re.IGNORECASE)
        md_sql    = re.search(r"```sql\s*(.*?)```", lm_text, re.DOTALL | re.IGNORECASE)
        reasoning_match = re.search(r"Reasoning:\s*(.*)", lm_text, re.IGNORECASE)

        if sql_match and sql_match.group(1).strip().lower().startswith("select"):
            sql = sql_match.group(1).strip()
        elif md_sql and md_sql.group(1).strip().lower().startswith("select"):
            sql = md_sql.group(1).strip()
        else:
            raise ValueError("No valid SQL query found in model response")

        if not sql.endswith(";"):
            sql += ";"
        reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
        return sql, reasoning

    def process(self, user_query: str, customer_id: Optional[str]):
        app_logger.info(f"Processing query: '{user_query}' (customer_id={customer_id or '-'})")
        if not user_query.strip():
            raise ValueError("Empty query provided")

        self.ensure_index()

        top_tables = self.embed.get_top_tables(user_query)
        app_logger.info(f"Top tables selected: {', '.join(top_tables) if top_tables else '—'}")
        if not top_tables:
            raise ValueError("No relevant tables found for this query")

        schemas = self.embed.get_table_schemas(top_tables)
        prompt_logger.info("SCHEMA JSON SENT TO LLM:\n" + _truncate("SCHEMA", schemas, self.cfg.log_schema_limit, self.cfg.log_full_prompt))

        full_prompt = self.lm.prompt(schemas, user_query, customer_id)
        prompt_logger.info("PROMPT TO LLM:\n" + _truncate("PROMPT", full_prompt, self.cfg.log_prompt_limit, self.cfg.log_full_prompt))

        lm_text = self.lm.generate(full_prompt)
        app_logger.info(f"LLM raw response:\n{lm_text}")
        sql, reasoning = self._extract_sql_and_reasoning(lm_text)

        query_logger.info(f"QUESTION: {user_query}")
        query_logger.info(f"TABLES: {', '.join(top_tables)}")
        query_logger.info(f"SQL: {sql}")

        df = self.db.execute_query(sql)
        return df, top_tables, sql, reasoning

# ───────────────────────── Exceptions & Routes ─────────────────────────
@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    app_logger.error(f"Unhandled exception: {exc}")
    app_logger.error(traceback.format_exc())
    return JSONResponse(status_code=500, content=ErrorResponse(detail=str(exc), error_type=type(exc).__name__).model_dump())

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    app_logger.error(f"Validation error: {exc}")
    return JSONResponse(status_code=422, content=ErrorResponse(detail=str(exc), error_type="ValidationError").model_dump())

app_instance: Optional[TableQueryApp] = None

@app.on_event("startup")
async def on_startup():
    global app_instance
    app_logger.info("Starting application…")
    app_instance = TableQueryApp()
    app_logger.info("Application ready.")

@app.get("/")
async def root():
    return {"message": "Postgres NLP→SQL API (REST) is running"}

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat(), "initialized": app_instance is not None}

@app.get("/metrics")
async def metrics():
    if not app_instance:
        raise HTTPException(status_code=500, detail="Application not initialized")
    return {
        "genai_stats": app_instance.gem.stats,
        "config": {
            "GENAI_MAX_RPS": app_instance.cfg.genai_max_rps,
            "GENAI_BURST": app_instance.cfg.genai_burst,
            "GENAI_RETRIES": app_instance.cfg.genai_retries,
            "GENAI_BACKOFF_BASE": app_instance.cfg.genai_backoff_base,
        }
    }

@app.post("/warmup")
async def warmup():
    if not app_instance:
        raise HTTPException(status_code=500, detail="Application not initialized")
    app_instance.ensure_index()
    return {"status": "ok"}

@app.post("/refresh-metadata")
async def refresh_metadata():
    if not app_instance:
        raise HTTPException(status_code=500, detail="Application not initialized")
    app_instance.embed = None
    app_instance.ensure_index()
    return {"status": "ok", "refreshed": True}

@app.post("/process-query")
async def process_query(req: QueryRequest):
    if not app_instance:
        raise HTTPException(status_code=500, detail="Application not initialized")
    try:
        df, tables, sql, reasoning = app_instance.process(req.query, req.customer_id or None)

        from io import StringIO
        buf = StringIO()
        if df.empty:
            csv_str = ""
            msg = "Query executed successfully but returned no results."
        else:
            df.to_csv(buf, index=False)
            csv_str = buf.getvalue()
            msg = "Query executed successfully."

        return {
            "message": msg,
            "tables": tables,
            "sql_query": sql,
            "csv": csv_str,
            "reasoning": reasoning,
            "answer": msg,
            "tables_inspected": [tables],
            "csv_result": csv_str,
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        app_logger.error(f"Error in /process-query: {e}")
        app_logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    app_logger.info("Starting server")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)