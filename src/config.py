# config.py
import os
import socket

# ============================================================
# HuggingFace offline / mirror settings
# Must be set BEFORE any huggingface/transformers import
# ============================================================
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("REQUESTS_CA_BUNDLE", "")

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
# MySQL database config
# ============================================================
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = os.getenv("MYSQL_PORT", "3306")
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "123456")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "ecommerce_db")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "deepseek")

DEEPSEEK_API_KEY = os.getenv(
    "DEEPSEEK_API_KEY",
    "sk-cfcee115a8cc4b87aecccf5a09193fdd"
)
DEEPSEEK_BASE_URL = os.getenv(
    "DEEPSEEK_BASE_URL",
    "https://api.deepseek.com/v1"
)
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "codellama:7b")

TEMPERATURE = 0.1
MAX_TOKENS = 512

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
FEWSHOT_DATA_PATH = os.path.join(os.path.dirname(__file__), "fewshot_examples.json")

TOP_K_TABLES = 5
TOP_K_COLUMNS = 10
SCHEMA_LINK_THRESHOLD = 0.01

AGENT_MAX_ITERATIONS = 15
AGENT_TOOL_TIMEOUT = 30

LOG_LEVEL = "INFO"