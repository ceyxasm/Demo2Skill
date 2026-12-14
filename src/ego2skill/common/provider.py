"""Explicit Codex authentication, shared by persistent and single-request calls."""
import os


def overrides(config):
    mode = config.get("auth_mode", "chatgpt")
    if mode not in ("api", "chatgpt"):
        raise ValueError("Codex auth_mode must be api or chatgpt")
    if mode == "chatgpt":
        return []
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise ValueError("API authentication requires OPENAI_API_KEY")
    return ["--config", 'model_provider="server_openai"', "--config",
            'model_providers.server_openai={name="OpenAI API",base_url="https://api.openai.com/v1",'
            'env_key="OPENAI_API_KEY",wire_api="responses",requires_openai_auth=false,supports_websockets=false}']
