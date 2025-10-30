import os, re, json, logging, traceback, requests, hashlib, pathlib
from datetime import datetime
from typing import Optional, Tuple, List, Dict, Any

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
    agent_logger  = mk_logger("agent_logger", "agent_trace.log")
    return app_logger, query_logger, agent_logger

app_logger, query_logger, agent_logger = setup_loggers()

# ───────────────────────── FastAPI ─────────────────────────
app = FastAPI(title="Postgres NLP→SQL (Gemini Agent + Hybrid Retrieval)", version="6.0.0")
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
        self.db_url = os.getenv("DATABASE_URL")
        if self.db_url and self.db_url.startswith("postgresql://"):
            self.db_url = self.db_url.replace("postgresql://", "postgresql+psycopg://", 1)
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.base_url = (os.getenv("GENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")).rstrip("/")
        self.gen_model = (os.getenv("GEN_MODEL", "gemini-1.5-flash-latest") or "").split("/")[-1]
        self.embedding_model = (os.getenv("EMBEDDING_MODEL", "text-embedding-004") or "").split("/")[-1]
        self.metadata_sql = os.getenv("METADATA_SQL", "SELECT table_name, table_description, column_name, column_description FROM metadata")
        self.embedding_dim = int(os.getenv("EMBEDDING_DIM", "768"))
        self.top_k = int(os.getenv("TOP_K", "5")) # Agent can now handle more tables, so default is higher
        self.embed_on_startup = os.getenv("EMBED_ON_STARTUP", "0") == "1"
        self.search_multiplier = int(os.getenv("RETRIEVAL_MULTIPLIER", "6"))
        self.mmr_lambda = float(os.getenv("MMR_LAMBDA", "0.5"))
        # NOTE: These weights should be tuned using an evaluation dataset for your specific schema
        self.rank_alpha = float(os.getenv("RANK_ALPHA", "0.7")) # semantic weight
        self.rank_beta  = float(os.getenv("RANK_BETA",  "0.2")) # table-name lexical weight
        self.rank_gamma = float(os.getenv("RANK_GAMMA", "0.1")) # columns lexical weight
        self.use_embed_cache = os.getenv("EMBED_CACHE", "1") == "1"
        self.embed_cache_dir = os.getenv("EMBED_CACHE_DIR", "cache")
        pathlib.Path(self.embed_cache_dir).mkdir(parents=True, exist_ok=True)
        missing = []
        if not self.db_url: missing.append("DATABASE_URL")
        if not self.gemini_api_key: missing.append("GEMINI_API_KEY")
        if missing:
            raise ValueError(f"Missing env vars: {', '.join(missing)}")

# ───────────────────────── Helpers (Unchanged) ─────────────────────────
def _tokenize(s: str) -> set: return set(re.findall(r"[a-z0-9]+", s.lower()))
def _singularize(word: str) -> str:
    if word.endswith("ies"): return word[:-3] + "y"
    if word.endswith("ses"): return word[:-2]
    if word.endswith("s") and not word.endswith("ss"): return word[:-1]
    return word
def _name_aliases(table: str) -> List[str]:
    t = table.split(".")[-1]
    base = t.replace("_", " ")
    forms = {t, base}
    s_tokens = " ".join(_singularize(w) for w in base.split())
    forms.add(s_tokens); forms.add(s_tokens.replace(" ", "_")); forms.add(base.replace(" ", "_"))
    return list(forms)
def _mmr_select(table_scores, table_vecs, qv, k, lam) -> List[str]:
    selected, candidates = [], set(table_scores.keys())
    def cos(a, b):
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-12
        return float(np.dot(a, b) / denom)
    while candidates and len(selected) < k:
        best, best_score = None, -1e9
        for t in candidates:
            relevance = cos(table_vecs[t], qv[0])
            diversity = 0.0 if not selected else max(cos(table_vecs[t], table_vecs[s]) for s in selected)
            mmr = lam * relevance - (1 - lam) * diversity
            if mmr > best_score: best, best_score = t, mmr
        selected.append(best); candidates.remove(best)
    return selected
def _fingerprint_metadata(rows) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()

# ───────────────────────── DB (Unchanged) ─────────────────────────
class DatabaseManager:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.engine: Engine = create_engine(self.cfg.db_url, pool_pre_ping=True)
        with self.engine.connect() as conn: conn.execute(text("SELECT 1"))
        app_logger.info("Connected to Postgres successfully.")
    def execute_query(self, query: str) -> pd.DataFrame:
        app_logger.info(f"Executing SQL: {query}")
        with self.engine.connect() as conn:
            return pd.read_sql_query(sql=text(query), con=conn)
    def _catalog_metadata_sql(self) -> str:
        return """
        SELECT c.table_schema || '.' || c.table_name AS table_name,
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
        except Exception as e:
            app_logger.warning(f"METADATA_SQL failed: {e}. Falling back to catalogs.")
        with self.engine.connect() as conn:
            rows = conn.execute(text(self._catalog_metadata_sql())).fetchall()
        if not rows: raise RuntimeError("No metadata found.")
        app_logger.info("Derived metadata from catalogs.")
        return [(r[0] or "", r[1] or "", r[2] or "", r[3] or "") for r in rows]

# ─────────────────── Gemini Client (UPGRADED FOR TOOL USE) ───────────────────
class GeminiREST:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "X-goog-api-key": self.cfg.gemini_api_key,
        })
        self.timeout = float(os.getenv("GENAI_TIMEOUT", "120"))
    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.cfg.base_url}/models/{path}"
        r = self.session.post(url, data=json.dumps(payload), timeout=self.timeout)
        try:
            data = r.json()
        except json.JSONDecodeError:
            r.raise_for_status()
            raise
        if r.status_code >= 400 or "error" in data:
            msg = data.get("error", {}).get("message") or str(data)
            app_logger.error(f"Gemini error {r.status_code} on {url}: {msg}")
            raise HTTPException(status_code=502, detail=f"Gemini error: {msg}")
        return data
    def embed_many(self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        vecs = []
        for t in texts:
            payload = {"model": f"models/{self.cfg.embedding_model}", "content": {"parts": [{"text": t}]}, "taskType": task_type}
            if self.cfg.embedding_dim > 0:
                payload["outputDimensionality"] = self.cfg.embedding_dim
            data = self._post(f"{self.cfg.embedding_model}:embedContent", payload)
            emb = data.get("embedding", {}).get("values")
            if not emb:
                raise HTTPException(status_code=502, detail="Gemini embedContent returned no vectors")
            vecs.append(np.array(emb, dtype=np.float32))
        return np.stack(vecs, axis=0)
    def generate_with_tools(self, conversation: List[Dict], tools: List[Dict]) -> Dict:
        payload = {
            "contents": conversation,
            "tools": [{"functionDeclarations": tools}],
            "tool_config": {"function_calling_config": {"mode": "ANY"}}
        }
        data = self._post(f"{self.cfg.gen_model}:generateContent", payload)
        try:
            return data["candidates"][0]["content"]["parts"][0]
        except (KeyError, IndexError):
            app_logger.error(f"Unexpected Gemini response structure: {data}")
            return {"text": "Error: Could not parse Gemini response."}

# ────────────────── EmbeddingManager (Largely Unchanged) ──────────────────
class EmbeddingManager:
    # ... (The entire EmbeddingManager class from your original code is unchanged)
    # ... It's a solid implementation of hybrid search, and the agent will use it as a tool.
    # ... I've omitted it here for brevity, but you should copy/paste your entire original
    # ... EmbeddingManager class right here. Its methods `get_top_tables` and
    # ... `get_table_schemas` will be wrapped as tools by the agent.
    # START PASTE of original EmbeddingManager class
    """
    Loads metadata from Postgres and builds a retrieval index with NO domain hardcodes
    and NO fallback heuristics. Ranking is:
        - semantic similarity from Gemini embeddings over (tables + aliases + columns)
        - PLUS schema-derived IDF-weighted lexical overlap (table/column names + descriptions)
        - MMR to diversify the final top-k tables
    """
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
            for alias in _name_aliases(t): name_tok |= _tokenize(alias)
            name_tok |= _tokenize(self.table_desc.get(t, ""))
            col_tok = set()
            for c in self.table_map.get(t, []):
                col_tok |= _tokenize(c)
                col_tok |= _tokenize(self.col_desc.get((t, c), ""))
            self.table_name_tokens[t] = name_tok
            self.table_column_tokens[t] = col_tok
        df: Dict[str, int] = {}
        for t in self.table_map.keys():
            seen = self.table_name_tokens[t] | self.table_column_tokens[t]
            for tok in seen: df[tok] = df.get(tok, 0) + 1
        self.token_df = df
        N = max(1, len(self.table_map))
        self.token_idf = {tok: float(np.log(1.0 + N / (1.0 + dfv))) for tok, dfv in df.items()}
    def _load_and_index(self) -> None:
        rows = self.db.load_metadata_rows()
        fp = _fingerprint_metadata(rows)
        cache_base   = os.path.join(self.cfg.embed_cache_dir, fp)
        index_path   = cache_base + ".faiss"
        meta_path    = cache_base + ".json"
        vectors_path = cache_base + ".npy"
        if self.cfg.use_embed_cache and all(os.path.exists(p) for p in [index_path, meta_path, vectors_path]):
            try:
                with open(meta_path, "r", encoding="utf-8") as f: meta = json.load(f)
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
                self.items.append({"type": "table", "table": table, "column": None, "text": f"{table} [table] {tdesc or ''}"})
                for alias in _name_aliases(table): self.items.append({"type": "alias", "table": table, "column": None, "text": f"{alias} [table-alias] of {table}"})
                self.table_map.setdefault(table, [])
                self.table_desc.setdefault(table, tdesc or "")
        for table, tdesc, col, cdesc in rows:
            self.table_map.setdefault(table, []).append(col)
            self.table_desc.setdefault(table, tdesc or "")
            self.col_desc[(table, col)] = cdesc or ""
            self.items.append({"type": "column", "table": table, "column": col, "text": f"{col} [column] {cdesc or ''} [table: {table}]"})
        texts = [it["text"] for it in self.items]
        vectors = self.gem.embed_many(texts)
        faiss.normalize_L2(vectors)
        self.item_vecs = vectors
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.emb_texts = texts
        self.table_refs = [it["table"] for it in self.items]
        app_logger.info(f"FAISS index built with {vectors.shape[0]} entries, dim={vectors.shape[1]}")
        self._build_lexical_space()
        if self.cfg.use_embed_cache:
            try:
                meta = { "table_map": self.table_map, "table_desc": self.table_desc,
                         "col_desc": {"|".join(k): v for k, v in self.col_desc.items()},
                         "items": self.items, "emb_texts": self.emb_texts, "table_refs": self.table_refs }
                with open(meta_path, "w", encoding="utf-8") as f: json.dump(meta, f, ensure_ascii=False)
                np.save(vectors_path, self.item_vecs)
                faiss.write_index(self.index, index_path)
                app_logger.info(f"Saved FAISS cache: {index_path}")
            except Exception as e:
                app_logger.warning(f"Failed to save embedding cache: {e}")
    @staticmethod
    def _minmax(d: Dict[str, float]) -> Dict[str, float]:
        if not d: return {}
        vals = list(d.values()); lo, hi = min(vals), max(vals)
        if hi <= lo: return {k: 0.0 for k in d}
        return {k: (v - lo) / (hi - lo) for k, v in d.items()}
    def get_top_tables(self, user_query: str) -> List[str]:
        if not self.index or self.item_vecs is None: raise RuntimeError("Index not initialized")
        q = user_query.strip()
        if not q: return []
        q_vec = self.gem.embed_many([q], task_type="RETRIEVAL_QUERY")
        faiss.normalize_L2(q_vec)
        Kitems = max(10, self.cfg.top_k * self.cfg.search_multiplier)
        scores, idx = self.index.search(q_vec, Kitems)
        table_sem_max, table_hits, table_vecs_accum = {}, {}, {}
        for rank, item_idx in enumerate(idx[0]):
            table = self.table_refs[item_idx]
            sim = float(scores[0][rank])
            if table not in table_sem_max or sim > table_sem_max[table]: table_sem_max[table] = sim
            table_hits[table] = table_hits.get(table, 0) + 1
            table_vecs_accum.setdefault(table, []).append(self.item_vecs[item_idx])
        if not table_sem_max: return []
        q_tokens = _tokenize(q)
        def idf_sum(tokens: set) -> float: return float(sum(self.token_idf.get(t, 0.0) for t in tokens))
        lex_name_raw, lex_cols_raw = {}, {}
        for t in table_sem_max.keys():
            ov_name = q_tokens & self.table_name_tokens.get(t, set())
            ov_cols = q_tokens & self.table_column_tokens.get(t, set())
            lex_name_raw[t] = idf_sum(ov_name)
            lex_cols_raw[t] = idf_sum(ov_cols)
        lex_name, lex_cols = self._minmax(lex_name_raw), self._minmax(lex_cols_raw)
        final_scores = {}
        for t, sem in table_sem_max.items():
            sem01 = (sem + 1.0) / 2.0
            final_scores[t] = (self.cfg.rank_alpha * sem01 + self.cfg.rank_beta * lex_name.get(t, 0.0) + self.cfg.rank_gamma * lex_cols.get(t, 0.0))
        table_vecs = {}
        for t, vecs in table_vecs_accum.items():
            if t not in final_scores: continue
            v = np.mean(np.stack(vecs, axis=0), axis=0)
            n = np.linalg.norm(v)
            table_vecs[t] = v / (n if n else 1.0)
        ranked = sorted(final_scores.keys(), key=lambda t: final_scores[t], reverse=True)
        top_log = []
        for t in ranked[:max(self.cfg.top_k*3, 10)]:
            sem01 = (table_sem_max[t] + 1.0) / 2.0
            top_log.append(f"{t}: hybrid={final_scores[t]:.3f} semMax={sem01:.3f} lexName={lex_name.get(t,0):.3f} lexCols={lex_cols.get(t,0):.3f} hits={table_hits.get(t,0)}")
        app_logger.info("Retrieval candidates: " + " | ".join(top_log))
        return _mmr_select({t: final_scores[t] for t in ranked}, table_vecs, q_vec, self.cfg.top_k, self.cfg.mmr_lambda)
    def get_table_schemas(self, tables: List[str]) -> str:
        schema = {"tables": []}
        for t in tables:
            cols = [{"column_name": c, "column_description": self.col_desc.get((t, c), "")} for c in self.table_map.get(t, [])]
            schema["tables"].append({"table_name": t, "table_description": self.table_desc.get(t, ""), "schema": cols})
        return json.dumps(schema, indent=2)
    # END PASTE of original EmbeddingManager class

# ───────────────────────── App (REWRITTEN FOR AGENTIC WORKFLOW) ─────────────────────────
class TableQueryApp:
    def __init__(self) -> None:
        self.cfg = Config()
        self.db  = DatabaseManager(self.cfg)
        self.gem = GeminiREST(self.cfg)
        self.embed: Optional[EmbeddingManager] = None
        if self.cfg.embed_on_startup:
            try:
                self.embed = EmbeddingManager(self.db, self.cfg, self.gem)
            except Exception as e:
                app_logger.warning(f"Embedding build on startup failed: {e}. Will build lazily.")

    def ensure_index(self):
        if self.embed is None:
            self.embed = EmbeddingManager(self.db, self.cfg, self.gem)

    def _get_tools(self):
        # Defines the functions the agent can call
        return [
            {
                "name": "get_relevant_tables",
                "description": "Searches the database metadata to find tables relevant to a user's query. Use this first to discover which tables might contain the answer.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"query": {"type": "STRING", "description": "The user's natural language query or a description of the information needed."}},
                    "required": ["query"],
                },
            },
            {
                "name": "get_schema_for_tables",
                "description": "Retrieves the detailed schema (columns, types, descriptions) for a specific list of tables. Use this after finding relevant tables to understand how to join them.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"tables": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "A list of table names, e.g., ['public.users', 'public.orders']"}},
                    "required": ["tables"],
                },
            },
            {
                "name": "execute_sql_query",
                "description": "Executes a PostgreSQL query against the database and returns the result as a CSV string. Use this as the final step once you have formulated a correct SQL query.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"sql": {"type": "STRING", "description": "The valid PostgreSQL query to execute."}},
                    "required": ["sql"],
                },
            },
        ]

    # These methods implement the actual tool logic
    def _tool_get_relevant_tables(self, query: str) -> str:
        self.ensure_index()
        tables = self.embed.get_top_tables(query)
        return json.dumps(tables)

    def _tool_get_schema_for_tables(self, tables: List[str]) -> str:
        self.ensure_index()
        return self.embed.get_table_schemas(tables)

    def _tool_execute_sql_query(self, sql: str) -> str:
        # This is where the self-correction happens. If SQL fails, the error is returned to the agent.
        try:
            if not sql.strip().lower().startswith("select"):
                raise ValueError("Only SELECT statements are allowed.")
            df = self.db.execute_query(sql)
            if df.empty:
                return "Query executed successfully but returned no results."
            # Limit rows to prevent huge outputs
            return df.head(500).to_csv(index=False)
        except Exception as e:
            return f"Error executing SQL: {e}"

    def process(self, user_query: str, customer_id: Optional[str]):
        app_logger.info(f"Processing query: '{user_query}' (customer_id={customer_id or '-'})")
        if not user_query.strip():
            raise ValueError("Empty query provided")

        tools = self._get_tools()
        tool_map = {
            "get_relevant_tables": self._tool_get_relevant_tables,
            "get_schema_for_tables": self._tool_get_schema_for_tables,
            "execute_sql_query": self._tool_execute_sql_query,
        }

        # The agent's conversation starts with a system prompt and the user's query
        cust_line = f"The user is filtered to customer_id = '{customer_id}'." if customer_id else ""
        system_prompt = f"""
You are an expert PostgreSQL data analyst. Your goal is to answer the user's question by generating and executing SQL against a database.
Follow these steps:
1. First, use the `get_relevant_tables` tool to find tables that seem related to the user's question.
2. Next, use the `get_schema_for_tables` tool to understand the columns and descriptions of the tables you found.
3. Once you have the schemas, formulate a valid PostgreSQL query to answer the question.
4. Finally, execute the query using the `execute_sql_query` tool.
5. If `execute_sql_query` returns an error, analyze the error, correct your SQL, and try again.
6. Once the query executes successfully, provide a concise, natural language answer to the user based on the query results. Do not show the user the CSV results directly.

{cust_line}
Only use the tools provided. Do not make up table or column names.
"""
        conversation = [
            {"role": "user", "parts": [{"text": system_prompt}]},
            {"role": "model", "parts": [{"text": "Understood. I am ready to help. What is the user's question?"}]},
            {"role": "user", "parts": [{"text": user_query}]},
        ]

        MAX_TURNS = 10
        for turn in range(MAX_TURNS):
            agent_logger.info(f"--- Agent Turn {turn + 1} ---")
            agent_logger.info(f"Conversation History: {json.dumps(conversation, indent=2)}")

            # Call Gemini with the current conversation and available tools
            response_part = self.gem.generate_with_tools(conversation, tools)
            agent_logger.info(f"Gemini Response Part: {response_part}")

            if "functionCall" in response_part:
                fc = response_part["functionCall"]
                tool_name = fc["name"]
                tool_args = fc.get("args", {})
                
                # Append the model's tool call to the conversation
                conversation.append({"role": "model", "parts": [{"functionCall": fc}]})
                agent_logger.info(f"Agent wants to call tool: {tool_name} with args: {tool_args}")

                if tool_name in tool_map:
                    try:
                        tool_result = tool_map[tool_name](**tool_args)
                    except Exception as e:
                        agent_logger.error(f"Error executing tool {tool_name}: {e}")
                        tool_result = f"An unexpected error occurred while running the tool: {e}"
                    
                    agent_logger.info(f"Tool '{tool_name}' result (truncated): {str(tool_result)[:1000]}")
                    # Append the tool's result to the conversation
                    conversation.append({"role": "tool", "parts": [{"functionResponse": {"name": tool_name, "response": {"content": tool_result}}}]})

                    # If the successful tool was execute_sql_query, we have our answer
                    if tool_name == "execute_sql_query" and not tool_result.startswith("Error"):
                         # Ask the model for a final, natural language summary
                        conversation.append({"role": "user", "parts": [{"text": "Please provide a final, natural language answer to the original question based on the result of the query you just ran."}]})
                        final_response_part = self.gem.generate_with_tools(conversation, tools)
                        final_answer = final_response_part.get("text", "The query was executed successfully.")
                        
                        # Extract details for logging/response
                        final_sql = tool_args.get("sql", "N/A")
                        tables_used = [p['functionCall']['args'].get('tables') for p in conversation if p['role'] == 'model' and p['parts'][0].get('functionCall', {}).get('name') == 'get_schema_for_tables']
                        
                        query_logger.info(f"QUESTION: {user_query}")
                        query_logger.info(f"TABLES INSPECTED: {tables_used}")
                        query_logger.info(f"FINAL SQL: {final_sql}")

                        return final_answer, tables_used, final_sql, tool_result

                else:
                    agent_logger.warning(f"Agent tried to call unknown tool: {tool_name}")
                    conversation.append({"role": "tool", "parts": [{"functionResponse": {"name": tool_name, "response": {"content": f"Error: Tool '{tool_name}' not found."}}}]})

            elif "text" in response_part:
                # The model decided to answer directly without a final tool call
                final_answer = response_part["text"]
                agent_logger.info(f"Agent provided a direct final answer: {final_answer}")
                # This is a less common path in a text-to-sql agent, but we handle it.
                return final_answer, [], "N/A", None

            else:
                raise ValueError("Invalid response from Gemini: No 'text' or 'functionCall'")

        raise RuntimeError("Agent failed to complete the task within the maximum number of turns.")

# ─────────────────── Exceptions & Routes (Mostly Unchanged) ───────────────────
@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    app_logger.error(f"Unhandled exception: {exc}\n{traceback.format_exc()}")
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
async def root(): return {"message": "Postgres NLP→SQL Agent API is running"}
@app.get("/health")
async def health(): return {"status": "ok"}

@app.post("/process-query")
async def process_query(req: QueryRequest):
    if not app_instance: raise HTTPException(status_code=503, detail="Application not initialized")
    try:
        answer, tables, sql, csv_data = app_instance.process(req.query, req.customer_id or None)
        return {"answer": answer, "tables_inspected": tables, "sql_query": sql, "csv_result": csv_data}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        app_logger.error(f"Error in /process-query: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {e}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)