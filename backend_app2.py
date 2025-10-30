import os, re, json, logging, traceback, requests, hashlib, pathlib, threading, random, time
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Set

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

app = FastAPI(title="Postgres NLP→SQL (Gemini REST + Enhanced Retrieval)", version="6.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

class QueryRequest(BaseModel):
    query: str
    customer_id: Optional[str] = ""

class ErrorResponse(BaseModel):
    detail: str
    error_type: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())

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
        self.top_k = int(os.getenv("TOP_K", "4"))  # Reduced from 5
        self.embed_on_startup = os.getenv("EMBED_ON_STARTUP", "0") == "1"

        self.log_schema_limit = int(os.getenv("LOG_SCHEMA_LIMIT", "4000"))
        self.log_prompt_limit = int(os.getenv("LOG_PROMPT_LIMIT", "8000"))
        self.log_full_prompt  = os.getenv("LOG_FULL_PROMPT", "1") == "1"

        # Enhanced retrieval parameters - tuned for precision
        self.initial_k = int(os.getenv("INITIAL_K", "6"))  # Reduced from 8
        self.semantic_weight = float(os.getenv("SEMANTIC_WEIGHT", "0.6"))  # Increased
        self.lexical_weight = float(os.getenv("LEXICAL_WEIGHT", "0.3"))
        self.fk_weight = float(os.getenv("FK_WEIGHT", "0.1"))  # Reduced
        self.rerank_diversity = float(os.getenv("RERANK_DIVERSITY", "0.4"))  # Increased diversity penalty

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
          LOWER(c.table_schema) || '.' || LOWER(c.table_name) AS table_name,
          obj_description(('"' || c.table_schema || '"."' || c.table_name || '"')::regclass) AS table_description,
          LOWER(c.column_name) AS column_name,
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
                normalized = []
                for r in rows:
                    table_name = (r[0] or "").strip()
                    if "." not in table_name:
                        table_name = f"public.{table_name.lower()}"
                    else:
                        schema, tbl = table_name.split(".", 1)
                        table_name = f"{schema.lower()}.{tbl.lower()}"
                    
                    normalized.append((
                        table_name,
                        r[1] or "",
                        (r[2] or "").strip().lower(),
                        r[3] or ""
                    ))
                return normalized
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

        # Foreign key relationships
        self.fk_graph: Dict[str, Set[str]] = {}  # table -> set of related tables
        
        self.emb_texts: List[str] = []
        self.table_refs: List[str] = []

        self.table_name_tokens: Dict[str, set] = {}
        self.table_column_tokens: Dict[str, set] = {}
        self.token_df: Dict[str, int] = {}
        self.token_idf: Dict[str, float] = {}

        self._load_and_index()

    def _infer_fk_relationships(self) -> None:
        """Infer foreign key relationships from column names ending in _id"""
        self.fk_graph = {t: set() for t in self.table_map.keys()}
        
        for table in self.table_map.keys():
            table_short = table.split(".")[-1]
            
            for col in self.table_map[table]:
                if col.endswith("_id"):
                    # Check if it's a self-reference
                    if col == f"{table_short}_id":
                        continue
                    
                    # Extract potential referenced table name
                    ref_base = col[:-3]  # Remove "_id"
                    
                    # Find matching tables
                    for other_table in self.table_map.keys():
                        other_short = other_table.split(".")[-1]
                        
                        # Check exact match, singular, or plural
                        if (other_short == ref_base or 
                            other_short == _singularize(ref_base) or
                            other_short == ref_base + "s" or
                            _singularize(other_short) == ref_base):
                            
                            # Bidirectional relationship
                            self.fk_graph[table].add(other_table)
                            self.fk_graph[other_table].add(table)
        
        # Log relationships
        for table, related in self.fk_graph.items():
            if related:
                app_logger.info(f"FK relationships for {table}: {', '.join(related)}")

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
                self._infer_fk_relationships()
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
            if not col: continue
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
        self._infer_fk_relationships()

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

    def _compute_fk_scores(self, candidate_tables: Set[str]) -> Dict[str, float]:
        """Compute FK connectivity scores for candidate tables"""
        fk_scores = {}
        
        for table in candidate_tables:
            # Count how many other candidate tables this table connects to
            connections = len(self.fk_graph.get(table, set()) & candidate_tables)
            fk_scores[table] = float(connections)
        
        return self._minmax(fk_scores)

    def _expand_with_bridge_tables(self, selected: List[str], all_candidates: Set[str]) -> List[str]:
        """Add bridge/junction tables that connect selected tables"""
        selected_set = set(selected)
        bridge_tables = []
        
        for table in all_candidates:
            if table in selected_set:
                continue
            
            # Check if this table bridges two or more selected tables
            connections = self.fk_graph.get(table, set()) & selected_set
            if len(connections) >= 2:
                bridge_tables.append((table, len(connections)))
        
        # Sort by number of connections and add top bridges
        bridge_tables.sort(key=lambda x: x[1], reverse=True)
        
        # Only add 1 bridge max to avoid bloat
        max_bridges = min(1, self.cfg.top_k // 4)
        for table, conn_count in bridge_tables[:max_bridges]:
            if table not in selected_set:
                selected.append(table)
                app_logger.info(f"Added bridge table: {table} (connects {conn_count} tables)")
        
        return selected

    def get_top_tables(self, user_query: str) -> List[str]:
        if not self.index or self.item_vecs is None:
            raise RuntimeError("Index not initialized")

        q = user_query.strip()
        if not q:
            return []

        q_vec = self.gem.embed_many([q], out_dim=self.cfg.embedding_dim)
        faiss.normalize_L2(q_vec)

        # Retrieve candidates - less aggressive now
        Kitems = max(12, self.cfg.initial_k * 2)
        scores, idx = self.index.search(q_vec, Kitems)

        # Aggregate scores per table
        table_sem_max: Dict[str, float] = {}
        table_hits: Dict[str, int] = {}

        for rank, item_idx in enumerate(idx[0]):
            if item_idx < 0 or item_idx >= len(self.table_refs): 
                continue
            table = self.table_refs[item_idx]
            sim = float(scores[0][rank])
            
            if table not in table_sem_max or sim > table_sem_max[table]:
                table_sem_max[table] = sim
            table_hits[table] = table_hits.get(table, 0) + 1

        if not table_sem_max:
            return []

        # Compute lexical scores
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
        
        # Normalize semantic scores to [0, 1]
        sem_normalized = self._minmax({t: (s + 1.0) / 2.0 for t, s in table_sem_max.items()})
        
        # Compute FK connectivity scores
        fk_scores = self._compute_fk_scores(set(table_sem_max.keys()))

        # Combined scoring with configurable weights
        final_scores: Dict[str, float] = {}
        for t in table_sem_max.keys():
            score = (
                self.cfg.semantic_weight * sem_normalized.get(t, 0.0) +
                self.cfg.lexical_weight * (lex_name.get(t, 0.0) + lex_cols.get(t, 0.0)) / 2.0 +
                self.cfg.fk_weight * fk_scores.get(t, 0.0)
            )
            final_scores[t] = score

        # Select top tables with diversity
        ranked = sorted(final_scores.keys(), key=lambda t: final_scores[t], reverse=True)
        
        # Log top candidates (fewer now)
        top_log = []
        for t in ranked[:min(8, len(ranked))]:
            top_log.append(
                f"{t}: {final_scores[t]:.3f} "
                f"(sem={sem_normalized.get(t,0):.2f} "
                f"lex={((lex_name.get(t,0)+lex_cols.get(t,0))/2):.2f} "
                f"fk={fk_scores.get(t,0):.2f})"
            )
        app_logger.info("Retrieval candidates: " + " | ".join(top_log))

        # Select diverse top-k using simple diversity re-ranking
        selected = []
        remaining = set(ranked)
        
        # Always add the top candidate
        if ranked:
            selected.append(ranked[0])
            remaining.remove(ranked[0])
        
        # Add diverse candidates
        while remaining and len(selected) < self.cfg.initial_k:
            best_table = None
            best_score = -1e9
            
            for candidate in remaining:
                # Base relevance score
                relevance = final_scores[candidate]
                
                # Diversity penalty - penalize if related to already selected
                diversity_penalty = 0.0
                for sel in selected:
                    # Check if they share FK relationships (means they're related)
                    if candidate in self.fk_graph.get(sel, set()):
                        diversity_penalty += 0.4  # Stronger penalty
                
                # Final score balances relevance and diversity
                score = relevance - self.cfg.rerank_diversity * diversity_penalty
                
                if score > best_score:
                    best_score = score
                    best_table = candidate
            
            if best_table:
                selected.append(best_table)
                remaining.remove(best_table)
            else:
                break
        
        # Expand with bridge tables that connect selected tables
        # Only if we have space and clear need
        if len(selected) < self.cfg.top_k:
            selected = self._expand_with_bridge_tables(selected, set(ranked[:10]))
        
        # Strict limit to top_k
        selected = selected[:self.cfg.top_k]
        
        app_logger.info(f"✓ Selected {len(selected)} tables: {', '.join(selected)}")
        return selected

    def get_table_schemas(self, tables: List[str]) -> str:
        schema = {"tables": []}
        for t in tables:
            cols = []
            for c in self.table_map.get(t, []):
                col_info = {
                    "column_name": c,
                    "column_description": self.col_desc.get((t, c), "")
                }
                
                if c.endswith("_id") and c != t.split(".")[-1] + "_id":
                    ref_table_name = c.replace("_id", "")
                    matching_tables = [
                        tbl for tbl in self.table_map.keys() 
                        if tbl.split(".")[-1] == ref_table_name or 
                           tbl.split(".")[-1] == _singularize(ref_table_name) or
                           tbl.split(".")[-1] == ref_table_name + "s"
                    ]
                    if matching_tables:
                        best_match = min(matching_tables, key=len)
                        col_info["foreign_key_hint"] = f"likely references {best_match}"
                
                cols.append(col_info)
                
            schema["tables"].append({
                "table_name": t,
                "table_description": self.table_desc.get(t, ""),
                "schema": cols,
            })
        return json.dumps(schema, indent=2)

class LanguageModelClient:
    def __init__(self, cfg: Config, gem: GeminiREST) -> None:
        self.cfg = cfg
        self.gem = gem
        self._cache: Dict[str, str] = {}

    def prompt(self, schemas: str, nlq: str, cust_id: Optional[str]) -> str:
        cust_line = f"(customer_id = {cust_id})" if cust_id else ""
        return f"""
You are an expert **PostgreSQL** SQL generator for a Neon-hosted database.

STRICT RESPONSE FORMAT (MANDATORY):
SQLQuery:
<single complete SQL statement ending with a semicolon>
Reasoning:
<one short line>

CRITICAL: Always start with "SQLQuery:" then "Reasoning:"

CRITICAL RULES - TABLE AND COLUMN NAMES:
1.  **ALL NAMES ARE LOWERCASE**: The schema JSON provides all table and column names in lowercase.
2.  **COPY NAMES EXACTLY**: You MUST copy names EXACTLY from the schema.
    -   `public.department`, NOT `public.Department`.
    -   `student_id`, NOT `StudentID` or `studentId`.
3.  **CHECK FOREIGN KEYS**: The schema provides a `foreign_key_hint`. Use this to determine JOIN relationships.
    -   If `column_name: "dept_id"` has `"foreign_key_hint": "likely references public.department"`,
    -   You MUST JOIN using `ON t1.dept_id = public.department.dept_id` (or its alias).

ALIAS USAGE:
❌ NEVER: `public.e.column_name` (schema on alias)
✅ ALWAYS: `e.column_name` (alias only)
✅ ALWAYS: `public.enrollment AS e` (schema on table name in FROM/JOIN)

SQL GENERATION RULES:

1.  **JOIN Strategy**:
    A.  **Use Exact Names from Schema**:
        -   Copy table names EXACTLY (lowercase: `public.department`, `public.clubmember`)
        -   Copy column names EXACTLY (lowercase: `student_id`, `club_member_id`)
    B.  **JOIN Construction**:
        -   Check `"foreign_key_hint"` in the schema JSON.
        -   Example: `ON s.student_id = er.student_id`
    C.  **JOIN Type**:
        -   "for each", "per", "count", "all X with their Y" → `LEFT JOIN` (preserves zero counts)
        -   "in", "with", "who have" → `INNER JOIN` (filters only matches)
    D.  **Multi-Table Path**:
        -   Follow `foreign_key_hint` chains.
        -   Use the SHORTEST logical path.

2.  **ORDER BY**: Always add ordering for deterministic sorting.
    -   **Primary sort**: Main aggregation or requested ordering (e.g., `COUNT(...) DESC`, `year DESC`)
    -   **Secondary sort**: Descriptive column for ties (e.g., `dept_name ASC`, `last_name ASC`)
    -   **Tertiary sort** (optional): Primary key only if needed for uniqueness
    -   **IMPORTANT**: Match the exact column order from the query intent
        - "highest first" → DESC on that metric
        - "alphabetical" → ASC on name column
        - Year ordering → typically DESC unless specified
    -   Examples:
        - `ORDER BY num_students DESC, d.dept_name ASC` (count query)
        - `ORDER BY year DESC` (year descending)
        - `ORDER BY last_name, first_name` (alphabetical)

3.  **Counting**: Always count PRIMARY KEY columns, not `*` (e.g., `COUNT(e.enrollment_id)`).

4.  **GROUP BY**: ALL non-aggregated SELECT columns MUST be in GROUP BY.

5.  **DISTINCT with ORDER BY**: When using SELECT DISTINCT, ORDER BY columns MUST appear in SELECT.
    -   ❌ WRONG: `SELECT DISTINCT p.first_name FROM ... ORDER BY p.last_name`
    -   ✅ CORRECT: `SELECT DISTINCT p.first_name, p.last_name FROM ... ORDER BY p.last_name`

6.  **Date Arithmetic (PostgreSQL)**:
    -   To find duration in days: `(date_column_1 - date_column_2)`
    -   To find average duration: `AVG(date_column_1 - date_column_2)::numeric(10,2)`
    -   `EXTRACT(YEAR FROM date_column)`
    -   `CURRENT_DATE`

6.  **LIMIT**: Only add LIMIT when query explicitly says: "top N", "first N", "X records".

PATTERNS:

Pattern A - Counting with Zero Preservation:
```sql
SELECT 
  parent.dept_id,
  parent.dept_name,
  COUNT(child.student_id) AS count
FROM public.department AS parent
LEFT JOIN public.student AS child ON child.dept_id = parent.dept_id
GROUP BY parent.dept_id, parent.dept_name
ORDER BY count DESC, parent.dept_name ASC;
```

Pattern B - Multi-Level Aggregation:
```sql
SELECT 
  s.student_id,
  s.first_name,
  s.last_name,
  AVG(er.marks)::numeric(10,2) AS avg_marks
FROM public.student AS s
JOIN public.examresult AS er ON er.student_id = s.student_id
JOIN public.exam AS e ON e.exam_id = er.exam_id
GROUP BY s.student_id, s.first_name, s.last_name
ORDER BY avg_marks DESC, s.last_name ASC;
```

SELF-CHECK BEFORE RESPONDING:
☑ Started with "SQLQuery:" then "Reasoning:"?
☑ Used lowercase table names (e.g., public.department)?
☑ Used lowercase column names (e.g., student_id)?
☑ Used foreign_key_hint for JOINs?
☑ All non-aggregated SELECT columns in GROUP BY?
☑ 2+ columns in ORDER BY?
☑ Used (date1 - date2) for date subtraction?

User Query {cust_line}: {nlq}

Database Schema (JSON):
{schemas}

IMPORTANT: All names in schema are lowercase. Copy them EXACTLY.

Generate SQL following ALL rules above.
""".strip()

    def generate(self, prompt: str) -> str:
        key = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        if key in self._cache:
            return self._cache[key]
        txt = self.gem.generate_text(prompt)
        self._cache[key] = txt
        return txt

class TableQueryApp:
    def __init__(self) -> None:
        self.cfg = Config()
        self.db = DatabaseManager(self.cfg)
        self.gem = GeminiREST(self.cfg)
        self.embed: Optional[EmbeddingManager] = None
        self.lm = LanguageModelClient(self.cfg, self.gem)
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

        sql = ""
        if sql_match and sql_match.group(1).strip().lower().startswith("select"):
            sql = sql_match.group(1).strip()
        elif md_sql and md_sql.group(1).strip().lower().startswith("select"):
            sql = md_sql.group(1).strip()
        
        if not sql:
            select_match = re.search(r"SELECT\s+.*?;", lm_text, re.DOTALL | re.IGNORECASE)
            if select_match:
                sql = select_match.group(0).strip()
            else:
                raise ValueError("No valid SQL query found in model response")

        if not sql.endswith(";"):
            sql += ";"
        reasoning = reasoning_match.group(1).strip() if reasoning_match else "No reasoning provided."
        return sql, reasoning

    def process(self, user_query: str, customer_id: Optional[str]):
        app_logger.info(f"Processing query: '{user_query}' (customer_id={customer_id or '-'})")
        if not user_query.strip():
            raise ValueError("Empty query provided")

        self.ensure_index()
        if self.embed is None:
            raise RuntimeError("EmbeddingManager failed to initialize")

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

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    app_logger.error(f"Unhandled exception: {exc}")
    app_logger.error(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            detail=str(exc),
            error_type=type(exc).__name__
        ).model_dump()
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    app_logger.error(f"Validation error: {exc}")
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            detail=str(exc),
            error_type="ValidationError"
        ).model_dump()
    )

app_instance: Optional[TableQueryApp] = None

@app.on_event("startup")
async def on_startup():
    global app_instance
    app_logger.info("Starting application…")
    app_instance = TableQueryApp()
    app_logger.info("Application ready.")

@app.get("/")
async def root():
    return {"message": "Postgres NLP→SQL API (Enhanced Retrieval) is running"}

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "initialized": app_instance is not None
    }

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

        results_json = []
        if df.empty:
            msg = "Query executed successfully but returned no results."
        else:
            results_json = df.to_dict(orient='records')
            msg = "Query executed successfully."

        return {
            "message": msg,
            "tables_inspected": tables,
            "sql_query": sql,
            "reasoning": reasoning,
            "results": results_json,
        }

    except ValueError as e:
        app_logger.warning(f"ValueError in /process-query: {e}")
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