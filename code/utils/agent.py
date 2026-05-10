import time

import backoff
import openai

from .openai_utils import AccessTerminatedException, OutOfQuotaException
from .openai_utils import model2max_context, model2max_output, num_tokens_from_string

try:
    from openai import APIConnectionError, APIError, InternalServerError, OpenAI, RateLimitError

    OPENAI_NEW_VERSION = True
    RETRY_EXCEPTIONS = (RateLimitError, APIError, APIConnectionError, InternalServerError)
except ImportError:
    try:
        from openai.error import APIConnectionError, APIError, RateLimitError, ServiceUnavailableError

        OPENAI_NEW_VERSION = False
        RETRY_EXCEPTIONS = (RateLimitError, APIError, APIConnectionError, ServiceUnavailableError)
        OpenAI = None
    except ImportError as exc:
        raise ImportError("OpenAI package is not installed. Run `pip install -r requirements.txt`.") from exc


support_models = ['gpt-3.5-turbo', 'deepseek-reasoner', 'deepseek-chat', 'gpt-4', 'gpt-4-0314']


def should_give_up_retry(exc: Exception) -> bool:
    """Do not retry for deterministic client-side errors."""
    msg = str(exc).lower()
    non_retryable_signals = (
        "invalid_api_key",
        "incorrect api key",
        "authentication",
        "401",
        "model_not_found",
        "does not exist",
        "invalid_request_error",
    )
    return any(signal in msg for signal in non_retryable_signals)


class Agent:
    def __init__(self, model_name: str, name: str, temperature: float, api_key: str, sleep_time: float = 0) -> None:
        """Create an agent."""
        self.model_name = model_name
        self.name = name
        self.temperature = float(temperature)
        self.api_key = api_key
        self.memory_lst = []
        self.last_usage = self._empty_usage()
        self.token_usage = self._empty_usage()
        self.api_calls = 0

        try:
            self.sleep_time = float(sleep_time)
        except (ValueError, TypeError):
            self.sleep_time = 0.0

        if "deepseek" in model_name.lower():
            self.base_url = "https://api.deepseek.com/v1"
        else:
            self.base_url = "https://api.openai.com/v1"

        if OPENAI_NEW_VERSION:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    @staticmethod
    def _empty_usage() -> dict:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _normalize_usage(self, usage) -> dict:
        normalized = self._empty_usage()
        if usage is None:
            return normalized

        if isinstance(usage, dict):
            normalized["prompt_tokens"] = int(usage.get("prompt_tokens", 0) or 0)
            normalized["completion_tokens"] = int(usage.get("completion_tokens", 0) or 0)
            normalized["total_tokens"] = int(usage.get("total_tokens", 0) or 0)
        else:
            normalized["prompt_tokens"] = int(getattr(usage, "prompt_tokens", 0) or 0)
            normalized["completion_tokens"] = int(getattr(usage, "completion_tokens", 0) or 0)
            normalized["total_tokens"] = int(getattr(usage, "total_tokens", 0) or 0)

        if normalized["total_tokens"] <= 0:
            normalized["total_tokens"] = normalized["prompt_tokens"] + normalized["completion_tokens"]
        return normalized

    def _estimate_usage(self, messages: "list[dict]", content: str) -> dict:
        prompt_tokens = 0
        for message in messages:
            prompt_tokens += num_tokens_from_string(str(message.get("content", "")), self.model_name)
            # Add a small per-message overhead to avoid undercounting chat formatting.
            prompt_tokens += 4
        prompt_tokens += 2

        completion_tokens = num_tokens_from_string(content or "", self.model_name)
        return {
            "prompt_tokens": int(prompt_tokens),
            "completion_tokens": int(completion_tokens),
            "total_tokens": int(prompt_tokens + completion_tokens),
        }

    def _record_usage(self, usage, messages: "list[dict]" = None, content: str = "") -> None:
        normalized = self._normalize_usage(usage)
        if normalized["total_tokens"] <= 0 and messages is not None:
            normalized = self._estimate_usage(messages, content)

        self.last_usage = normalized
        for key, value in normalized.items():
            self.token_usage[key] += int(value)
        self.api_calls += 1

    def get_usage_snapshot(self) -> dict:
        snapshot = dict(self.token_usage)
        snapshot["api_calls"] = int(self.api_calls)
        return snapshot

    @backoff.on_exception(backoff.expo, RETRY_EXCEPTIONS, max_tries=20, giveup=should_give_up_retry)
    def query(self, messages: "list[dict]", max_tokens: int, temperature: float) -> str:
        """Make a query."""
        time.sleep(float(self.sleep_time))

        assert self.model_name in support_models, f"Not support {self.model_name}. Choices: {support_models}"

        try:
            if OPENAI_NEW_VERSION:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = response.choices[0].message.content
                self._record_usage(getattr(response, "usage", None), messages=messages, content=content)
                return content

            response = openai.ChatCompletion.create(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                api_key=self.api_key,
            )
            content = response['choices'][0]['message']['content']
            self._record_usage(response.get('usage'), messages=messages, content=content)
            return content

        except RateLimitError as e:
            error_msg = str(e)
            if not OPENAI_NEW_VERSION and hasattr(e, 'user_message'):
                error_msg = e.user_message
            error_msg = error_msg.lower()

            if "quota" in error_msg or "exceeded" in error_msg or "insufficient" in error_msg:
                raise OutOfQuotaException(self.api_key)
            if "terminated" in error_msg or "violation" in error_msg or "banned" in error_msg:
                raise AccessTerminatedException(self.api_key)
            raise
        except Exception as e:
            error_msg = str(e).lower()
            if "invalid_api_key" in error_msg or "incorrect api key" in error_msg or "authentication" in error_msg:
                provider = "DeepSeek" if "deepseek" in self.model_name.lower() else "OpenAI"
                raise ValueError(
                    f"Authentication failed for {provider}. "
                    f"Check your API key and ensure model/provider match (current model: {self.model_name})."
                ) from e
            print(f"API call failed (model: {self.model_name}): {e}")
            raise

    def set_meta_prompt(self, meta_prompt: str):
        self.memory_lst.append({"role": "system", "content": f"{meta_prompt}"})

    def add_event(self, event: str):
        self.memory_lst.append({"role": "user", "content": f"{event}"})

    def add_memory(self, memory: str):
        self.memory_lst.append({"role": "assistant", "content": f"{memory}"})
        print(f"----- {self.name} -----\n{memory}\n")

    def ask(self, temperature: float = None):
        num_context_token = sum([num_tokens_from_string(m["content"], self.model_name) for m in self.memory_lst])

        if self.model_name in model2max_context:
            max_context = model2max_context[self.model_name]
        else:
            max_context = 65536 if "deepseek" in self.model_name.lower() else 4096

        max_token = max_context - num_context_token - 100
        max_output = model2max_output.get(self.model_name, 4096)
        max_token = min(max_token, max_output)
        if max_token < 10:
            max_token = 10

        temp = float(temperature) if temperature is not None else self.temperature
        return self.query(self.memory_lst, max_token, temp)
