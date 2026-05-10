import tiktoken


model2max_context = {
    "deepseek-reasoner": 65536,
    "deepseek-chat": 65536,
    "gpt-4": 7900,
    "gpt-4-0314": 7900,
    "gpt-3.5-turbo-0301": 3900,
    "gpt-3.5-turbo": 3900,
    "text-davinci-003": 4096,
    "text-davinci-002": 4096,
}


model2max_output = {
    "deepseek-reasoner": 8192,
    "deepseek-chat": 8192,
    "gpt-4": 4096,
    "gpt-4-0314": 4096,
    "gpt-3.5-turbo-0301": 4096,
    "gpt-3.5-turbo": 4096,
    "text-davinci-003": 4096,
    "text-davinci-002": 4096,
}


class OutOfQuotaException(Exception):
    """Raised when the key exceeded the current quota"""

    def __init__(self, key, cause=None):
        super().__init__(f"No quota for key: {key}")
        self.key = key
        self.cause = cause

    def __str__(self):
        if self.cause:
            return f"{super().__str__()}. Caused by {self.cause}"
        else:
            return super().__str__()


class AccessTerminatedException(Exception):
    """Raised when the key has been terminated"""

    def __init__(self, key, cause=None):
        super().__init__(f"Access terminated key: {key}")
        self.key = key
        self.cause = cause

    def __str__(self):
        if self.cause:
            return f"{super().__str__()}. Caused by {self.cause}"
        else:
            return super().__str__()


def num_tokens_from_string(string: str, model_name: str) -> int:
    """Returns the number of tokens in a text string."""
    # DeepSeek模型使用cl100k_base编码（与GPT-3.5/4相同）
    if "deepseek" in model_name.lower():
        encoding_name = "cl100k_base"
    elif "gpt-4" in model_name.lower():
        encoding_name = "cl100k_base"
    elif "gpt-3.5" in model_name.lower():
        encoding_name = "cl100k_base"
    elif "davinci" in model_name.lower():
        encoding_name = "p50k_base"
    else:
        encoding_name = "cl100k_base"  # 默认

    encoding = tiktoken.get_encoding(encoding_name)
    num_tokens = len(encoding.encode(string))
    return num_tokens



# class OutOfQuotaException(Exception):
#     "Raised when the key exceeded the current quota"
#     def __init__(self, key, cause=None):
#         super().__init__(f"No quota for key: {key}")
#         self.key = key
#         self.cause = cause
#
#     def __str__(self):
#         if self.cause:
#             return f"{super().__str__()}. Caused by {self.cause}"
#         else:
#             return super().__str__()
#
# class AccessTerminatedException(Exception):
#     "Raised when the key has been terminated"
#     def __init__(self, key, cause=None):
#         super().__init__(f"Access terminated key: {key}")
#         self.key = key
#         self.cause = cause
#
#     def __str__(self):
#         if self.cause:
#             return f"{super().__str__()}. Caused by {self.cause}"
#         else:
#             return super().__str__()
#
# def num_tokens_from_string(string: str, model_name: str) -> int:
#     """Returns the number of tokens in a text string."""
#     encoding = tiktoken.encoding_for_model(model_name)
#     num_tokens = len(encoding.encode(string))
#     return num_tokens
