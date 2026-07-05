"""LangGraph utilities"""

import os
from typing import Dict, Any, Optional, List
from dotenv import load_dotenv
import json
import json_repair
from pathlib import Path

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_community.callbacks.manager import get_openai_callback
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from eval_aware_poster_gen.generation.core.state.poster_state import ModelConfig

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parent

for _env_path in (PROJECT_ROOT / ".env", PACKAGE_ROOT / ".env"):
    if _env_path.exists():
        load_dotenv(_env_path, override=True)
load_dotenv(override=True) # reload env every time

OPENAI_COMPATIBLE_PROVIDERS = {"openai", "zhipu", "moonshot", "Minimax", "Alibaba"}


def _normalize_openai_base_url(base_url: str | None) -> str | None:
    """Accept either an API base URL or a full chat-completions endpoint."""
    if not base_url:
        return None
    normalized = base_url.strip().rstrip("/")
    suffix = "/chat/completions"
    if normalized.endswith(suffix):
        normalized = normalized[: -len(suffix)]
        print(
            "[config] OPENAI_BASE_URL points to a chat-completions endpoint; "
            f"using API base URL instead: {normalized}"
        )
    return normalized


def create_model(config: ModelConfig):
    """create chat model from config"""
    # common timeout settings for all providers
    timeout_settings = {
        'request_timeout': 500,  # 2 minutes for request timeout
        'max_retries': 2,        # reduce retries at model level since we have tenacity
    }
    
    if config.provider == 'openai':
        openai_kwargs = {
            'model_name': config.model_name,
            'temperature': config.temperature,
            'max_tokens': config.max_tokens,
            'api_key': os.getenv('OPENAI_API_KEY'),
            'request_timeout': timeout_settings['request_timeout'],
            'max_retries': timeout_settings['max_retries'],
        }
        base_url = _normalize_openai_base_url(os.getenv('OPENAI_BASE_URL'))
        if base_url:
            openai_kwargs['base_url'] = base_url
            
        return ChatOpenAI(**openai_kwargs)
    elif config.provider == 'anthropic':
        from langchain_anthropic import ChatAnthropic

        anthropic_kwargs = {
            'model': config.model_name,
            'temperature': config.temperature,
            'max_tokens': config.max_tokens,
            'api_key': os.getenv('ANTHROPIC_API_KEY'),
            'timeout': timeout_settings['request_timeout'],
            'max_retries': timeout_settings['max_retries'],
        }
        base_url = os.getenv('ANTHROPIC_BASE_URL')
        if base_url:
            anthropic_kwargs['base_url'] = base_url
            
        return ChatAnthropic(**anthropic_kwargs)
    elif config.provider == 'google':
        from langchain_google_genai import ChatGoogleGenerativeAI

        google_kwargs = {
            'model': config.model_name,
            'temperature': config.temperature,
            'max_output_tokens': config.max_tokens,
            'google_api_key': os.getenv('GOOGLE_API_KEY'),
            'timeout': timeout_settings['request_timeout'],
            'max_retries': timeout_settings['max_retries'],
        }
        base_url = os.getenv('GOOGLE_BASE_URL')
        if base_url:
            google_kwargs['base_url'] = base_url
            
        return ChatGoogleGenerativeAI(**google_kwargs)
    elif config.provider == 'zhipu':
        zhipu_kwargs = {
            'model': config.model_name,
            'temperature': config.temperature,
            'max_tokens': config.max_tokens,
            'api_key': os.getenv('ZHIPU_API_KEY'),
            'timeout': timeout_settings['request_timeout'],
            'max_retries': timeout_settings['max_retries'],
        }
        base_url = _normalize_openai_base_url(os.getenv('ZHIPU_BASE_URL'))
        if base_url:
            zhipu_kwargs['base_url'] = base_url
            
        return ChatOpenAI(**zhipu_kwargs)
    elif config.provider == 'moonshot':
        moonshot_kwargs = {
            'model': config.model_name,
            'temperature': config.temperature,
            'max_tokens': config.max_tokens,
            'api_key': os.getenv('MOONSHOT_API_KEY'),
            'timeout': timeout_settings['request_timeout'],
            'max_retries': timeout_settings['max_retries'],
        }
        base_url = _normalize_openai_base_url(os.getenv('MOONSHOT_BASE_URL'))
        if base_url:
            moonshot_kwargs['base_url'] = base_url
            
        return ChatOpenAI(**moonshot_kwargs)
    elif config.provider == 'Minimax':
        minimax_kwargs = {
            'model': config.model_name,
            'temperature': config.temperature,
            'max_tokens': config.max_tokens,
            'api_key': os.getenv('MINIMAX_API_KEY'),
            'timeout': timeout_settings['request_timeout'],
            'max_retries': timeout_settings['max_retries'],
        }
        base_url = _normalize_openai_base_url(os.getenv('MINIMAX_BASE_URL'))
        if base_url:
            minimax_kwargs['base_url'] = base_url
            
        return ChatOpenAI(**minimax_kwargs)
    elif config.provider == 'Alibaba':
        alibaba_kwargs = {
            'model': config.model_name,
            'temperature': config.temperature,
            'max_tokens': config.max_tokens,
            'api_key': os.getenv('ALIBABA_API_KEY'),
            'timeout': timeout_settings['request_timeout'],
            'max_retries': timeout_settings['max_retries'],
        }
        base_url = _normalize_openai_base_url(os.getenv('ALIBABA_BASE_URL'))
        if base_url:
            alibaba_kwargs['base_url'] = base_url
            
        return ChatOpenAI(**alibaba_kwargs)
    else:
        raise ValueError(f"unsupported provider: {config.provider}")


def _openai_client_for_provider(config: ModelConfig) -> OpenAI:
    env_map = {
        "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL"),
        "zhipu": ("ZHIPU_API_KEY", "ZHIPU_BASE_URL"),
        "moonshot": ("MOONSHOT_API_KEY", "MOONSHOT_BASE_URL"),
        "Minimax": ("MINIMAX_API_KEY", "MINIMAX_BASE_URL"),
        "Alibaba": ("ALIBABA_API_KEY", "ALIBABA_BASE_URL"),
    }
    api_key_env, base_url_env = env_map[config.provider]
    kwargs = {
        "api_key": os.getenv(api_key_env),
        "timeout": 500,
        "max_retries": 2,
    }
    base_url = _normalize_openai_base_url(os.getenv(base_url_env))
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _to_openai_message(message: Any) -> Dict[str, Any]:
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
    }
    message_type = getattr(message, "type", None)
    role = role_map.get(message_type, "user")
    return {"role": role, "content": getattr(message, "content", str(message))}


def _extract_openai_completion(completion: Any) -> tuple[str, int, int]:
    """Read completion content from official SDK objects or JSON-like gateways."""
    if isinstance(completion, str):
        stripped = completion.lstrip()
        if stripped.startswith("<"):
            raise RuntimeError(
                "OpenAI-compatible endpoint returned HTML instead of JSON. "
                "Check OPENAI_BASE_URL: it must be an API base URL, usually ending with /v1, "
                "or leave it empty for the official OpenAI endpoint."
            )
        try:
            completion = json.loads(completion)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "OpenAI-compatible endpoint returned a plain string instead of a chat completion JSON object."
            ) from exc

    if isinstance(completion, dict):
        choices = completion.get("choices") or []
        message = (choices[0].get("message") or {}) if choices else {}
        usage = completion.get("usage") or {}
        return (
            message.get("content") or "",
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
        )

    content = completion.choices[0].message.content or ""
    usage = getattr(completion, "usage", None)
    return (
        content,
        int(getattr(usage, "prompt_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or 0),
    )


class LangGraphAgent:
    """langgraph agent wrapper"""

    def __init__(self, system_msg: str, config: ModelConfig, state=None, agent_name: str = "unknown"):
        self.system_msg = system_msg
        self.config = config
        self.model = None if config.provider in OPENAI_COMPATIBLE_PROVIDERS else create_model(config)
        self.openai_client = _openai_client_for_provider(config) if config.provider in OPENAI_COMPATIBLE_PROVIDERS else None
        self.history = [SystemMessage(content=system_msg)]
        self.state = state
        self.agent_name = agent_name

    def reset(self):
        """reset conversation"""
        self.history = [SystemMessage(content=self.system_msg)]
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def step(self, message: str) -> 'AgentResponse':
        """process message and return response"""
        # check if message is json with image data
        try:
            msg_data = json.loads(message)
            if isinstance(msg_data, list) and any("image_url" in item for item in msg_data):
                # vision model call
                return self._step_vision(msg_data)
        except:
            pass
        
        # regular text call
        self.history.append(HumanMessage(content=message))
        
        # keep conversation window
        if len(self.history) > 10:
            self.history = [self.history[0]] + self.history[-9:]
        
        # get response with token tracking
        input_tokens, output_tokens = 0, 0
        try:
            if self.config.provider in OPENAI_COMPATIBLE_PROVIDERS:
                completion = self.openai_client.chat.completions.create(
                    model=self.config.model_name,
                    messages=[_to_openai_message(item) for item in self.history],
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
                content, input_tokens, output_tokens = _extract_openai_completion(completion)
                response = AIMessage(content=content)
            else:
                response = self.model.invoke(self.history)
                # estimate tokens for non-openai
                input_tokens = len(message.split()) * 1.3
                output_tokens = len(response.content.split()) * 1.3
        except Exception as e:
            error_msg = f"model call failed: {e}"
            print(error_msg)
            
            # provide more specific error information
            if "timeout" in str(e).lower() or "read operation timed out" in str(e).lower():
                print(f"[warning]  Timeout error detected for {self.config.provider} {self.config.model_name}")
                print("Hint: Possible solutions:")
                print("   - Check your internet connection")
                print("   - Verify API key is valid")
                print("   - Try using a different model provider")
                print("   - Consider increasing timeout settings")
            elif "rate limit" in str(e).lower():
                print(f"[warning]  Rate limit exceeded for {self.config.provider}")
                print("Hint: Consider adding delays between requests")
            elif "authentication" in str(e).lower() or "api key" in str(e).lower():
                print(f"[warning]  Authentication error for {self.config.provider}")
                print("Hint: Check your API key configuration")
            
            input_tokens = len(message.split()) * 1.3
            output_tokens = 100
            raise
        
        self.history.append(response)

        if self.state is not None and hasattr(self.state.get('timing_metrics'), 'add_api_call'):
            self.state['timing_metrics'].add_api_call(self.agent_name, 'text', int(input_tokens), int(output_tokens))

        return AgentResponse(response.content, input_tokens, output_tokens)
    
    def _step_vision(self, messages: List[Dict]) -> 'AgentResponse':
        """handle vision model calls"""
        # convert to proper format
        content = []
        for msg in messages:
            if msg.get("type") == "text":
                content.append({"type": "text", "text": msg["text"]})
            elif msg.get("type") == "image_url":
                content.append({
                    "type": "image_url",
                    "image_url": msg["image_url"]
                })
        
        human_msg = HumanMessage(content=content)
        
        # get response
        input_tokens, output_tokens = 0, 0
        try:
            if self.config.provider in OPENAI_COMPATIBLE_PROVIDERS:
                completion = self.openai_client.chat.completions.create(
                    model=self.config.model_name,
                    messages=[_to_openai_message(self.history[0]), _to_openai_message(human_msg)],
                    temperature=self.config.temperature,
                    max_tokens=self.config.max_tokens,
                )
                content_text, input_tokens, output_tokens = _extract_openai_completion(completion)
                response = AIMessage(content=content_text)
            else:
                response = self.model.invoke([self.history[0], human_msg])
                # estimate tokens
                input_tokens = 200  # rough estimate for image
                output_tokens = len(response.content.split()) * 1.3
        except Exception as e:
            error_msg = f"vision model call failed: {e}"
            print(error_msg)
            
            # provide more specific error information for vision calls
            if "timeout" in str(e).lower() or "read operation timed out" in str(e).lower():
                print(f"[warning]  Vision timeout error detected for {self.config.provider} {self.config.model_name}")
                print("Hint: Vision calls may take longer due to image processing")
                print("   - Consider using a different vision model")
                print("   - Check image size and format")
            elif "rate limit" in str(e).lower():
                print(f"[warning]  Rate limit exceeded for vision calls on {self.config.provider}")
            elif "authentication" in str(e).lower() or "api key" in str(e).lower():
                print(f"[warning]  Authentication error for vision calls on {self.config.provider}")


            raise

        if self.state is not None and hasattr(self.state.get('timing_metrics'), 'add_api_call'):
            self.state['timing_metrics'].add_api_call(self.agent_name, 'vision', int(input_tokens), int(output_tokens))

        return AgentResponse(response.content, input_tokens, output_tokens)


class AgentResponse:
    """agent response with token tracking"""
    def __init__(self, content: str, input_tokens: int, output_tokens: int):
        self.content = content
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


def extract_json(response: str) -> Dict[str, Any]:
    """extract json from model response"""
    
    # find json code block
    start = response.find("```json")
    end = response.rfind("```")
    
    if start != -1 and end != -1 and end > start:
        json_content = response[start + 7:end].strip()
    else:
        json_content = response.strip()
    
    try:
        return json_repair.loads(json_content)
    except Exception as e:
        raise ValueError(f"failed to parse json: {e}")


def load_prompt(path: str) -> str:
    """load prompt template from file"""
    prompt_path = Path(path)
    if not prompt_path.exists() and path.startswith("config/prompts/"):
        prompt_path = PACKAGE_ROOT / "prompts" / Path(path).name
    with open(prompt_path, 'r', encoding='utf-8') as f:
        return f.read()


