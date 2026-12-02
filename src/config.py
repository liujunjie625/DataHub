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

# --- SQLite（可选）：直接挂载本地 .sqlite/.db 文件，可与 MySQL 混用 ---
SQLITE_DATABASE = os.getenv("SQLITE_DATABASE", "")
SQLITE_DATABASES = os.getenv("SQLITE_DATABASES", "")


def get_database_configs():
    """Build list of database configurations from environment.

    支持两种引擎：
      - ``mysql``（默认）——连接 MySQL 服务器；
      - ``sqlite``——直接挂载本地 ``.sqlite``/``.db`` 文件
        （Spider / BIRD 等公开 NL2SQL 基准通常是 SQLite 文件）。

    解析来源（按顺序；MySQL 与 SQLite 配置可以混合共存）：
      1. ``DATABASES`` 环境变量——完整 JSON 数组，可显式指定 engine::

           [{"name":"sales","database":"sales_db"},
            {"engine":"sqlite","path":"D:/data/bird/student.sqlite","name":"student"}]

      2. ``MYSQL_DATABASES`` 环境变量——逗号分隔的数据库名（同一服务器）
      3. ``SQLITE_DATABASES`` 环境变量——分号分隔的 SQLite 文件路径
      4. ``MYSQL_DATABASE`` 环境变量——单库模式（向后兼容）
      5. ``SQLITE_DATABASE`` 环境变量——单个 SQLite 文件

    SQLite 条目键：
      - ``path`` —— SQLite 文件路径（必填）
      - ``name`` —— 逻辑别名（默认取文件名去扩展名）
    """
    import json as _json
    import os.path as _osp

    def _sqlite_cfg(path, name=None):
        full = _osp.abspath(_osp.expanduser(str(path).strip().strip('"')))
        alias = name or _osp.splitext(_osp.basename(full))[0] or full
        return {"name": alias, "engine": "sqlite", "path": full}

    # Method 1: Full JSON config via DATABASES env var
    db_json = os.getenv("DATABASES")
    if db_json:
        try:
            configs = []
            for raw_cfg in _json.loads(db_json):
                cfg = dict(raw_cfg)
                if str(cfg.get("engine", "mysql")).lower() == "sqlite":
                    path = cfg.get("path") or cfg.get("database") or ""
                    if not path:
                        continue
                    entry = _sqlite_cfg(path, cfg.get("name"))
                    for k, v in cfg.items():
                        if k not in ("name", "path", "engine", "database"):
                            entry[k] = v
                    configs.append(entry)
                else:
                    cfg.setdefault("name", cfg["database"])
                    cfg.setdefault("host", MYSQL_HOST)
                    cfg.setdefault("port", MYSQL_PORT)
                    cfg.setdefault("user", MYSQL_USER)
                    cfg.setdefault("password", MYSQL_PASSWORD)
                    cfg.setdefault("engine", "mysql")
                    configs.append(cfg)
            if configs:
                return configs
        except Exception:
            pass  # fall through on parse errors

    configs = []

    # Method 2: Comma-separated MySQL database names (same server)
    db_list = os.getenv("MYSQL_DATABASES", "")
    for name in [n.strip() for n in db_list.split(",") if n.strip()]:
        configs.append({
            "name": name,
            "engine": "mysql",
            "host": MYSQL_HOST,
            "port": MYSQL_PORT,
            "user": MYSQL_USER,
            "password": MYSQL_PASSWORD,
            "database": name,
        })

    # Method 3: Semicolon-separated SQLite file paths
    sq_list = os.getenv("SQLITE_DATABASES", "")
    for p in [x.strip() for x in sq_list.split(";") if x.strip()]:
        configs.append(_sqlite_cfg(p))

    # Method 4/5: single-source fallback（保持旧行为，且不与方法 2/3 重复）
    if MYSQL_DATABASE and not any(
        str(c.get("engine", "mysql")) == "mysql" for c in configs
    ):
        configs.append({
            "name": MYSQL_DATABASE,
            "engine": "mysql",
            "host": MYSQL_HOST,
            "port": MYSQL_PORT,
            "user": MYSQL_USER,
            "password": MYSQL_PASSWORD,
            "database": MYSQL_DATABASE,
        })
    if SQLITE_DATABASE and not any(
        c.get("engine") == "sqlite" for c in configs
    ):
        configs.append(_sqlite_cfg(SQLITE_DATABASE))

    # Nothing configured — return empty; GUI dialog or env vars are needed
    return configs


# Resolved list of database configs used by the rest of the application
DATABASES = get_database_configs()


# --- 多平台数据源（非数据库）：files 目录 / http 接口 -----------------
# 通过 .env 的 SOURCES_JSON 登记，示例：
#   SOURCES_JSON=[{"id":"monthly","type":"files","path":"D:/data/reports",
#                  "description":"月报Excel目录","tags":["月报","考勤"]},
#                 {"id":"open-meteo","type":"http","base_url":"https://api.open-meteo.com",
#                  "description":"天气开放接口","tags":["天气"]}]
def get_platform_sources():
    """宽容解析 SOURCES_JSON；坏项跳过，不抛异常。"""
    import json as _json
    raw = os.getenv("SOURCES_JSON", "").strip()
    if not raw:
        return []
    try:
        items = _json.loads(raw)
    except Exception:
        return []
    out, seen = [], set()
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        sid = str(it.get("id") or "").strip()
        typ = str(it.get("type") or "").strip().lower()
        if not sid or sid in seen or typ not in ("files", "http"):
            continue
        if typ == "files" and not str(it.get("path") or "").strip():
            continue
        if typ == "http" and not str(it.get("base_url") or "").strip():
            continue
        seen.add(sid)
        out.append({
            "id": sid, "type": typ,
            "path": str(it.get("path") or ""),
            "base_url": str(it.get("base_url") or ""),
            "description": str(it.get("description") or ""),
            "tags": [str(t) for t in (it.get("tags") or [])],
        })
    return out


PLATFORM_SOURCES = get_platform_sources()

# 当前使用的模型服务商：custom(任意 OpenAI 兼容接口) / ollama(本地)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "custom")

# ============================================================
# 通用 OpenAI 兼容接口 —— 换模型只改下面三项
# 任何兼容 OpenAI /chat/completions 协议的服务都能接：
#   通义千问、Kimi、DeepSeek、OpenAI、vLLM、Ollama(OpenAI 端点)…
# ============================================================
# ── 模型凭证唯一读取点 ─────────────────────────────────────────────
# 以后要改 API 密钥的环境变量名、优先级顺序、默认端点/模型，只改下面这一处函数；
# 其他模块（llm_api / agent_pydantic）一律通过 get_llm_credentials() 取值。
LLM_ENV_NAMES = ("MODEL_API_KEY", "LLM_BASE_URL", "LLM_MODEL")   # 面向用户的提示名
_DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
_DEFAULT_MODEL = "qwen3.8-flash"


def get_llm_credentials() -> dict:
    """实时读取（调用时现查环境变量，系统变量 > .env > 默认值）。"""
    return {
        "api_key": os.getenv("MODEL_API_KEY", "") or os.getenv("LLM_API_KEY", ""),
        "base_url": os.getenv("LLM_BASE_URL", "") or _DEFAULT_BASE_URL,
        "model": os.getenv("LLM_MODEL", "") or _DEFAULT_MODEL,
    }


# 导入期快照（兼容旧引用方式 from src.config import LLM_*）
_BOOT = get_llm_credentials()
LLM_API_KEY = _BOOT["api_key"]
LLM_BASE_URL = _BOOT["base_url"]
LLM_MODEL = _BOOT["model"]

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
# 长期记忆：自动沉淀的案例单独存文件（不入库 Git，也不碰上面的种子文件）
FEWSHOT_AUTO_PATH = os.getenv(
    "FEWSHOT_AUTO_PATH", os.path.join(os.path.dirname(__file__), "fewshot_auto.json")
)
FEWSHOT_MAX_AUTO = int(os.getenv("FEWSHOT_MAX_AUTO", "500"))
FEWSHOT_TOP_K = int(os.getenv("FEWSHOT_TOP_K", "3"))
# 相似度低于该值的案例不注入，防止不相干案例误导 SQL
FEWSHOT_MIN_SIM = float(os.getenv("FEWSHOT_MIN_SIM", "0.35"))

TOP_K_TABLES = 5
TOP_K_COLUMNS = 10
SCHEMA_LINK_THRESHOLD = 0.01

AGENT_MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "20"))
AGENT_TOOL_TIMEOUT = 30
# 一轮查询总预算：agent 内部先到点（可留部分结果收尾），GUI 再晚一步回收线程
AGENT_RUNTIME_TIMEOUT = int(os.getenv("AGENT_RUNTIME_TIMEOUT", "180"))
# 单次网页请求超时（登录墙平台页面普遍又大又慢，10s 拿不到就放弃该 URL）
WEB_HTTP_TIMEOUT = int(os.getenv("WEB_HTTP_TIMEOUT", "10"))

LOG_LEVEL = "INFO"
