# llm_api.py
import logging
import os
import time
import requests
from openai import OpenAI, APITimeoutError, APIConnectionError
from src.config import (
    LLM_PROVIDER,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    TEMPERATURE,
    MAX_TOKENS
)

logger = logging.getLogger(__name__)

MAX_RETRIES = 2
RETRY_BACKOFF = 1.0

# 支持的服务商：custom（任意 OpenAI 兼容接口）+ ollama（本地）
KNOWN_PROVIDERS = {"custom", "ollama"}

# 常见写法都映射到 custom，避免用户填错就掉进本地 Ollama
PROVIDER_ALIASES = {
    "openai": "custom",
    "openai_compatible": "custom",
    "openai-compatible": "custom",
    "compatible": "custom",
}


def _cloud_config(provider):
    """返回服务商配置。

    每次创建 LLMAPI 时重新读环境变量，因此不用重启程序，
    改完 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL 就能换模型。
    """
    if provider != "custom":
        return None
    return {
        "label": "自定义兼容接口",
        "api_key": os.getenv("LLM_API_KEY", LLM_API_KEY),
        "base_url": os.getenv("LLM_BASE_URL", LLM_BASE_URL),
        "model": os.getenv("LLM_MODEL", LLM_MODEL),
    }


def _resolve_provider():
    """读取当前服务商。

    故意留到创建 LLMAPI 时才读，这样 GUI 下拉框、命令行 --model
    在程序运行中途切换服务商也能立刻生效。
    """
    provider = (os.getenv("LLM_PROVIDER") or LLM_PROVIDER or "").strip().lower()
    provider = PROVIDER_ALIASES.get(provider, provider)
    if provider not in KNOWN_PROVIDERS:
        logger.warning("未知的服务商 '%s'，已回退到 custom。", provider)
        provider = "custom"
    return provider


def _retry_call(fn, *args, max_retries=MAX_RETRIES, **kwargs):
    """Call fn with retry on network/DNS/timeout errors."""
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            return fn(*args, **kwargs)
        except (APITimeoutError, APIConnectionError) as e:
            last_error = e
            wait = RETRY_BACKOFF ** attempt
            logger.warning(
                "Network error on attempt %d/%d, retrying in %.1fs: %s",
                attempt, max_retries, wait, e
            )
            time.sleep(wait)
        except Exception as e:
            last_error = e
            break
    raise last_error


class LLMAPI:
    def __init__(self):
        self.provider = _resolve_provider()
        self.temperature = TEMPERATURE
        self.max_tokens = MAX_TOKENS

        cloud = _cloud_config(self.provider)
        self._cloud = cloud
        if cloud is not None:
            missing = self._missing_cloud_fields(cloud)
            if missing:
                logger.warning(
                    "%s 配置不完整，缺少：%s。请补全 src/config.py 或环境变量。",
                    cloud["label"], "、".join(missing),
                )
            import httpx
            self.client = OpenAI(
                # 缺 Key/URL 时用占位符顶着，避免程序启动阶段就崩；
                # 真正发请求之前会由 _ensure_cloud_key() 给出人话提示
                api_key=cloud["api_key"] or "MISSING_API_KEY",
                base_url=cloud["base_url"] or "http://invalid.local/v1",
                # 云端请求要带上较长的表结构 + 工具定义，超时放宽一些
                timeout=httpx.Timeout(60.0, connect=10.0),
                max_retries=2,
            )
            self.model = cloud["model"] or "unknown-model"
            self.base_url = cloud["base_url"]
        else:
            self.client = None
            self.model = OLLAMA_MODEL
            self.base_url = OLLAMA_BASE_URL

    def generate(self, prompt):
        if self.client is not None:
            self._ensure_cloud_key()
            return self._generate_openai(prompt)
        return self._generate_ollama(prompt)

    def _ensure_cloud_key(self):
        """云端服务商配置不完整时，抛一句中文提示，而不是让 openai 库抛英文异常。"""
        cloud = self._cloud
        if cloud is None:
            return
        missing = self._missing_cloud_fields(cloud)
        if missing:
            raise RuntimeError(
                f"{cloud['label']} 配置不完整，缺少：{'、'.join(missing)}。"
                f"请在 src/config.py 里填写，或先设置同名环境变量；"
                f"也可以在界面右上角切换到 ollama 使用本地模型。"
            )

    def _missing_cloud_fields(self, cloud):
        """返回当前服务商缺失的配置项（用对应的环境变量名表示）。"""
        if self.provider != "custom" or not cloud:
            return []
        keys = ("api_key", "base_url", "model")
        names = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
        return [name for key, name in zip(keys, names) if not cloud.get(key)]

    def _generate_openai(self, prompt):
        try:
            kwargs = dict(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的SQL生成助手，仅输出SQL语句。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            response = _retry_call(self.client.chat.completions.create, **kwargs)
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"{self.provider} generate error: {e}")
            return None

    def _generate_ollama(self, prompt):
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False
        }
        try:
            response = requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
            return response.json().get("response", "").strip()
        except Exception as e:
            logger.error(f"Ollama API error: {e}")
            return None

    def chat(self, messages, tools=None, tool_choice="auto"):
        if self.client is not None:
            self._ensure_cloud_key()
            return self._chat_openai(messages, tools, tool_choice)
        return self._chat_ollama_fallback(messages)

    def _chat_openai(self, messages, tools, tool_choice):
        kwargs = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        try:
            logger.debug("Calling %s chat with %d messages%s",
                         self.provider,
                         len(messages),
                         " + tools" if tools else "")
            response = _retry_call(self.client.chat.completions.create, **kwargs)
            # 部分推理模型把思考过程放在
            # reasoning_content 字段里，顺手捞出来给界面展示
            msg = response.choices[0].message
            reasoning = getattr(msg, 'reasoning_content', None)
            if reasoning:
                logger.debug("Captured reasoning_content (%d chars)", len(reasoning))
                # 挂一个自定义属性，方便 agent 读取
                msg._reasoning_content = reasoning
            return response
        except Exception as e:
            logger.error(f"{self.provider} chat error: {e}")
            raise

    def chat_stream(self, messages, tools=None, tool_choice="auto"):
        """Stream chat completions, yielding text chunks as they arrive.

        Yields dicts with type: "text", "done", or "error".
        Note: streaming is only used for final text responses, not during tool-calling loops.
        """
        if self.client is not None:
            self._ensure_cloud_key()
            yield from self._chat_stream_openai(messages, tools, tool_choice)
        else:
            result = self._chat_ollama_fallback(messages)
            text = result.choices[0].message.content or ""
            yield {"type": "text", "content": text}
            yield {"type": "done", "content": text}

    def _chat_stream_openai(self, messages, tools, tool_choice):
        kwargs = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice
        try:
            response = _retry_call(
                lambda **kw: self.client.chat.completions.create(**kw),
                **kwargs
            )
            full_text = ""
            for chunk in response:
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    full_text += delta.content
                    yield {"type": "text", "content": delta.content}
            yield {"type": "done", "content": full_text}
        except Exception as e:
            logger.error(f"{self.provider} stream error: {e}")
            yield {"type": "error", "content": str(e)}

    def _chat_ollama_fallback(self, messages):
        prompt_parts = []
        tool_results = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                prompt_parts.append(f"## 系统指令\n{content}")
            elif role == "tool":
                tool_id = msg.get("tool_call_id", "")
                prompt_parts.append(f"[工具返回 id={tool_id}]\n{content}")
                tool_results.append(content)
            elif role == "assistant":
                if content:
                    prompt_parts.append(f"[助手] {content}")
                tc = msg.get("tool_calls", [])
                if tc:
                    for t in tc:
                        fn = t.get("function", {})
                        prompt_parts.append(
                            f"[助手调用工具] {fn.get('name', '?')}"
                            f"({fn.get('arguments', '')})"
                        )
            else:
                prompt_parts.append(content)

        if tool_results:
            prompt_parts.append(
                "\n请根据上面的工具返回结果，生成最终回答（仅输出自然语言，不要调用工具）。"
            )

        combined = "\n\n".join(prompt_parts)
        text = self.generate(combined)
        from types import SimpleNamespace
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=text,
                    tool_calls=None
                )
            )]
        )
