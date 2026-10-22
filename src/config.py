# config.py
import os
import socket


def _load_dotenv():
    """从项目根目录的 .env 读取配置（无需额外依赖）。

    已存在的系统环境变量优先，不会被 .env 覆盖。
    这样换电脑时只需复制 .env.example 为 .env 并填写，无需改代码。
    """
    from pathlib import Path

    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

# ============================================================
# HuggingFace offline / mirror settings
# Must be set BEFORE any huggingface/transformers import
# ============================================================
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

# Force offline mode to bypass DNS - set to "1" when model is cached
os.environ.setdefault("TRANSFORMERS_OFFLINE", os.getenv("TRANSFORMERS_OFFLINE", "0"))
os.environ.setdefault("HF_HUB_OFFLINE", os.getenv("HF_HUB_OFFLINE", "0"))


def _patch_hf_for_network_resilience():
    """Monkey-patch huggingface_hub to retry on WinError 10013 and
    fall back to local cache when network is blocked."""
    try:
        import huggingface_hub
        import huggingface_hub.file_download
        import huggingface_hub.utils._http
        import time
        import logging as _logging
        _logger = _logging.getLogger("hf_patch")

        _orig_http_backoff = huggingface_hub.utils._http.http_backoff

        def _patched_http_backoff(method, url, **kwargs):
            for attempt in range(1, 3):
                try:
                    return _orig_http_backoff(method, url, **kwargs)
                except RuntimeError as e:
                    if "closed" in str(e).lower() and attempt < 2:
                        _logger.warning("HTTP client closed, retrying...")
                        time.sleep(2)
                        continue
                    raise
                except OSError as e:
                    if hasattr(e, "winerror") and e.winerror == 10013:
                        if attempt < 2:
                            _logger.warning("WinError 10013, retrying...")
                            time.sleep(2)
                            continue
                    raise
            raise RuntimeError("Network blocked after retries.")

        huggingface_hub.utils._http.http_backoff = _patched_http_backoff

        _orig_download = huggingface_hub.file_download.hf_hub_download

        def _patched_download(repo_id, filename, **kwargs):
            try:
                return _orig_download(repo_id, filename, **kwargs)
            except (RuntimeError, OSError, ConnectionError) as e:
                err_msg = str(e).lower()
                is_blocked = any(kw in err_msg for kw in (
                    "10013", "closed", "access permissions",
                    "connection", "timeout", "forbidden",
                    "name or service not known", "getaddrinfo", "11004",
                ))
                if is_blocked:
                    cache_dir = os.environ.get(
                        "HF_HUB_CACHE",
                        os.path.join(os.path.expanduser("~"),
                                     ".cache", "huggingface", "hub")
                    )
                    for root, dirs, files in os.walk(cache_dir):
                        if filename in files:
                            cached = os.path.join(root, filename)
                            _logger.warning("Using cached: %s", cached)
                            return cached
                    _logger.warning(
                        "File '%s' not in cache and network blocked.", filename
                    )
                raise

        huggingface_hub.file_download.hf_hub_download = _patched_download
    except ImportError:
        pass


_patch_hf_for_network_resilience()


# ============================================================
# MySQL database config (supports multiple databases)
# ============================================================
# Shared connection defaults (used when per-database config omits a field)
# NOTE: Password is intentionally NOT hardcoded — set MYSQL_PASSWORD env var,
#       use the DATABASES JSON config, or enter credentials in the GUI dialog.
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = os.getenv("MYSQL_PORT", "3306")
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "")


def get_database_configs():
    """Build list of database configurations from environment.

    Resolution order (first match wins):
      1. ``DATABASES`` env var — full JSON array of per-database configs::

           [{"name":"sales","host":"10.0.0.1","database":"sales_db"},
            {"name":"hr","database":"hr_db"}]

      2. ``MYSQL_DATABASES`` env var — comma-separated database names (same
         server / same credentials)::

           "student_course_db,orders_db,products_db"

      3. ``MYSQL_DATABASE`` env var (or its default) — single-database mode
         (full backward compatibility).

    Each config dict supports these keys (all optional except ``database``):
      - ``name``       — logical alias shown to the agent (defaults to ``database``)
      - ``host``       — falls back to ``MYSQL_HOST``
      - ``port``       — falls back to ``MYSQL_PORT``
      - ``user``       — falls back to ``MYSQL_USER``
      - ``password``   — falls back to ``MYSQL_PASSWORD``
      - ``database``   — actual MySQL database name on the server
    """
    # Method 1: Full JSON config via DATABASES env var
    db_json = os.getenv("DATABASES")
    if db_json:
        try:
            import json as _json
            configs = _json.loads(db_json)
            for cfg in configs:
                cfg.setdefault("name", cfg["database"])
                cfg.setdefault("host", MYSQL_HOST)
                cfg.setdefault("port", MYSQL_PORT)
                cfg.setdefault("user", MYSQL_USER)
                cfg.setdefault("password", MYSQL_PASSWORD)
            return configs
        except Exception:
            pass  # fall through on parse errors

    # Method 2: Comma-separated list of database names (same server)
    db_list = os.getenv("MYSQL_DATABASES")
    if db_list:
        names = [n.strip() for n in db_list.split(",") if n.strip()]
        return [
            {
                "name": name,
                "host": MYSQL_HOST,
                "port": MYSQL_PORT,
                "user": MYSQL_USER,
                "password": MYSQL_PASSWORD,
                "database": name,
            }
            for name in names
        ]

    # Method 3: Single database from MYSQL_DATABASE env var (backward compatible)
    if MYSQL_DATABASE:
        return [
            {
                "name": MYSQL_DATABASE,
                "host": MYSQL_HOST,
                "port": MYSQL_PORT,
                "user": MYSQL_USER,
                "password": MYSQL_PASSWORD,
                "database": MYSQL_DATABASE,
            }
        ]

    # Nothing configured — return empty; GUI dialog or env vars are needed
    return []


# Resolved list of database configs used by the rest of the application
DATABASES = get_database_configs()

# 当前使用的模型服务商：custom(任意 OpenAI 兼容接口) / ollama(本地)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "custom")

# ============================================================
# 通用 OpenAI 兼容接口 —— 换模型只改下面三项
# 任何兼容 OpenAI /chat/completions 协议的服务都能接：
#   通义千问、Kimi、DeepSeek、OpenAI、vLLM、Ollama(OpenAI 端点)…
# ============================================================
# 密钥不再写死在代码里：请在 .env 或系统环境变量中设置 LLM_API_KEY
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

# ============================================================
# Agent / SQL 执行策略
# ============================================================
# Agent 后端：pydantic（默认，pydantic-ai）/ legacy（旧的自研 ReAct 循环）
AGENT_BACKEND = os.getenv("AGENT_BACKEND", "pydantic").strip().lower()

# 是否允许写操作（默认关闭；开启后 UPDATE/DELETE 仍强制要求 WHERE）
ALLOW_DANGEROUS_SQL = os.getenv(
    "ALLOW_DANGEROUS_SQL", "0"
).lower() in ("1", "true", "yes", "on")

# 单次查询最多返回多少行
MAX_RESULT_ROWS = int(os.getenv("MAX_RESULT_ROWS", "1000"))

# 单条 SQL 的执行超时（秒）
QUERY_TIMEOUT_SEC = int(os.getenv("QUERY_TIMEOUT_SEC", "30"))

# 完整查询结果的落盘目录与保留天数
RESULT_DIR = os.getenv(
    "RESULT_DIR", os.path.join(os.path.dirname(__file__), "results")
)
RESULT_RETENTION_DAYS = int(os.getenv("RESULT_RETENTION_DAYS", "7"))

# 会话线程 / 结构化知识库的 SQLite 文件
THREADS_DB_PATH = os.getenv(
    "THREADS_DB_PATH", os.path.join(os.path.dirname(__file__), "threads.db")
)
KNOWLEDGE_DB_PATH = os.getenv(
    "KNOWLEDGE_DB_PATH", os.path.join(os.path.dirname(__file__), "knowledge.db")
)

# 回传给模型的预览大小
MODEL_PREVIEW_BYTES = int(os.getenv("MODEL_PREVIEW_BYTES", str(12 * 1024)))
MODEL_PREVIEW_ROWS = int(os.getenv("MODEL_PREVIEW_ROWS", "20"))

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "codellama:7b")

TEMPERATURE = 0.1
MAX_TOKENS = 4096

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
FEWSHOT_DATA_PATH = os.path.join(os.path.dirname(__file__), "fewshot_examples.json")

TOP_K_TABLES = 5
TOP_K_COLUMNS = 10
SCHEMA_LINK_THRESHOLD = 0.01

AGENT_MAX_ITERATIONS = 15
AGENT_TOOL_TIMEOUT = 30

LOG_LEVEL = "INFO"
