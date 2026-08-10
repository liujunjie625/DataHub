# llm_api.py
import logging
import time
import requests
from openai import OpenAI, APITimeoutError, APIConnectionError
from src.config import (
    LLM_PROVIDER,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    TEMPERATURE,
    MAX_TOKENS
)

logger = logging.getLogger(__name__)

MAX_RETRIES = 2
RETRY_BACKOFF = 1.0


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
        self.provider = LLM_PROVIDER
        self.temperature = TEMPERATURE
        self.max_tokens = MAX_TOKENS

        if self.provider == "deepseek":
            import httpx
            self.client = OpenAI(
                api_key=DEEPSEEK_API_KEY,
                base_url=DEEPSEEK_BASE_URL,
                timeout=httpx.Timeout(15.0, connect=5.0),
                max_retries=2,
            )
            self.model = DEEPSEEK_MODEL
        else:
            self.client = None
            self.model = OLLAMA_MODEL
            self.base_url = OLLAMA_BASE_URL

    def generate(self, prompt):
        if self.provider == "deepseek":
            return self._generate_deepseek(prompt)
        else:
            return self._generate_ollama(prompt)

    def _generate_deepseek(self, prompt):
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
            logger.error(f"DeepSeek API error: {e}")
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
        if self.provider == "deepseek":
            return self._chat_deepseek(messages, tools, tool_choice)
        else:
            return self._chat_ollama_fallback(messages)

    def _chat_deepseek(self, messages, tools, tool_choice):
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
            logger.debug("Calling DeepSeek chat with %d messages%s",
                         len(messages),
                         " + tools" if tools else "")
            response = _retry_call(self.client.chat.completions.create, **kwargs)
            # Extract reasoning_content (DeepSeek deep-thinking / reasoner)
            msg = response.choices[0].message
            reasoning = getattr(msg, 'reasoning_content', None)
            if reasoning:
                logger.debug("Captured reasoning_content (%d chars)", len(reasoning))
                # Attach as a custom attribute so the agent can access it
                msg._reasoning_content = reasoning
            return response
        except Exception as e:
            logger.error(f"DeepSeek chat error: {e}")
            raise

    def chat_stream(self, messages, tools=None, tool_choice="auto"):
        """Stream chat completions, yielding text chunks as they arrive.

        Yields dicts with type: "text", "done", or "error".
        Note: streaming is only used for final text responses, not during tool-calling loops.
        """
        if self.provider == "deepseek":
            yield from self._chat_stream_deepseek(messages, tools, tool_choice)
        else:
            result = self._chat_ollama_fallback(messages)
            text = result.choices[0].message.content or ""
            yield {"type": "text", "content": text}
            yield {"type": "done", "content": text}

    def _chat_stream_deepseek(self, messages, tools, tool_choice):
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
            logger.error(f"DeepSeek stream error: {e}")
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