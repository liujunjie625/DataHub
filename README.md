# NL2SQL Agent - 自然语言转SQL智能查询助手

基于 ReAct Agent 架构的 NL2SQL 工具，支持自然语言查询自动生成 SQL 并执行。

## 功能特性

- **智能 Schema 链接**：自动识别相关表/字段，支持中文注释理解
- **ReAct Agent 循环**：自主调用工具（Schema 搜索、值链接、歧义澄清、SQL 校验）
- **复杂查询拆解**：自动将复合需求拆分为子问题
- **安全防火墙**：硬拦截 DELETE/DROP/ALTER，仅允许 SELECT
- **连续对话**：多轮记忆 + 上下文继承
- **结果转述**：自动将 SQL 结果翻译为中文总结
- **用户反馈**：👍/👎 评价自动优化 Few-shot 库
- **全链路追溯**：每次查询保存问题→Schema→SQL→结果完整日志

## 环境要求

- Python 3.10+
- MySQL 数据库
- DeepSeek API Key（或本地 Ollama）

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 启动 GUI（离线模式，模型从缓存加载）
run_gui_offline.bat

# 或命令行交互模式
python main.py
```

## 项目结构

```
agent.py              # ReAct Agent 核心循环
tools.py              # 11个工具定义与实现
database.py           # MySQL 连接、Schema、值链接、安全防火墙
schema_linker.py      # 语义 Schema 链接（embedding）
dynamic_fewshot.py    # Few-shot 动态检索
clarifier.py          # 歧义检测与澄清
llm_api.py            # LLM API 封装（DeepSeek/Ollama）
trace_logger.py       # 全链路追溯日志
gui.py                # Tkinter 对话式 GUI
config.py             # 全局配置
```

## 许可证

MIT
