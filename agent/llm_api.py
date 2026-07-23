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