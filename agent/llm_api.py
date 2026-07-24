# llm_api.py
import logging
import requests
from openai import OpenAI
from config import (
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

class LLMAPI:
    def __init__(self):
        self.provider = LLM_PROVIDER
        self.temperature = TEMPERATURE
        self.max_tokens = MAX_TOKENS

        if self.provider == "deepseek":
            self.client = OpenAI(
                api_key=DEEPSEEK_API_KEY,
                base_url=DEEPSEEK_BASE_URL
            )
            self.model = DEEPSEEK_MODEL
        else:
            self.client = None
            self.model = OLLAMA_MODEL
            self.base_url = OLLAMA_BASE_URL

    # ------------------------------------------------------------------
    # 原有 generate() — Pipeline 模式用，不动
    # ------------------------------------------------------------------
    def generate(self, prompt):
        if self.provider == "deepseek":
            return self._generate_deepseek(prompt)
        else:
            return self._generate_ollama(prompt)

    def _generate_deepseek(self, prompt):
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一个专业的SQL生成助手，仅输出SQL语句。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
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

    # ------------------------------------------------------------------
    # 新增 chat() — Agent 模式用，支持 function calling
    # ------------------------------------------------------------------
    def chat(self, messages, tools=None, tool_choice="auto"):
        """Send a chat completion request with optional function calling.

        Args:
            messages: List of message dicts (system/user/assistant/tool roles)
            tools: List of OpenAI function tool definitions, or None
            tool_choice: "auto", "none", or a specific tool dict

        Returns:
            The full ChatCompletion response object. Caller inspects
            response.choices[0].message for content and/or tool_calls.
        """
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
            return self.client.chat.completions.create(**kwargs)
        except Exception as e:
            logger.error(f"DeepSeek chat error: {e}")
            raise

    def _chat_ollama_fallback(self, messages):
        """Ollama fallback: concatenate messages into one prompt.
        Returns a pseudo-response mimicking the OpenAI structure.
        """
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

        # 如果上一轮有工具结果，在 prompt 末尾强调
        if tool_results:
            prompt_parts.append(
                "\n请根据上面的工具返回结果，生成最终回答（仅输出自然语言，不要调用工具）。"
            )

        combined = "\n\n".join(prompt_parts)
        text = self.generate(combined)
        # 构造兼容 OpenAI response 的伪对象
        from types import SimpleNamespace
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content=text,
                    tool_calls=None
                )
            )]
        )