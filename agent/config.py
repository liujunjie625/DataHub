# config.py
import os

# HuggingFace 镜像（国内加速，必须在任何模型导入前设置）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ============================================================
# MySQL 数据库配置
# ============================================================
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = os.getenv("MYSQL_PORT", "3306")
MYSQL_USER = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "060205")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "student_course_db")

# LLM 后端选择
LLM_PROVIDER = "deepseek"   # 或 "ollama"

# ============================================================
# DeepSeek 配置 — 在下方直接填写你的 API Key 和 Base URL
# 也可以通过环境变量 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL 设置
# ============================================================
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-cfcee115a8cc4b87aecccf5a09193fdd")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# ============================================================
# Ollama 配置（备用）— 在下方直接填写
# ============================================================
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "codellama:7b")

# 公共参数
TEMPERATURE = 0.1
MAX_TOKENS = 512

# Embedding 模型（多语言，支持中文语义匹配）
EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"

# Few-Shot 样例文件
FEWSHOT_DATA_PATH = "fewshot_examples.json"

# Schema 链接参数
TOP_K_TABLES = 5
TOP_K_COLUMNS = 10
SCHEMA_LINK_THRESHOLD = 0.01  # 相似度阈值

# ============================================================
# Agent 模式配置
# ============================================================
AGENT_MAX_ITERATIONS = 15       # ReAct 循环最大迭代次数
AGENT_TOOL_TIMEOUT = 30         # 单个工具调用超时秒数

# 日志级别
LOG_LEVEL = "INFO"