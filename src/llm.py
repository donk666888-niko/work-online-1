"""智谱 ChatGLM 的 LangChain 适配器。

为什么要自己写这个类，而不是直接用 langchain_community 里的 ChatZhipuAI？
1. 少一层依赖：不需要 langchain-community（它体积大、版本容易和 core 对不上）。
2. 可控：超时、重试、usage 统计、流式结束块都能自己决定。
3. 这正是面试常问的「你怎么把非 OpenAI 模型接进 LangChain」——答案就是
   继承 BaseChatModel，实现 _generate / _stream，再把消息格式做一次转换。

上层链（prompt | llm | parser）完全不需要知道底层是智谱，这就是适配器模式。
"""

from __future__ import annotations

import time
from typing import Any, Dict, Iterator, List, Optional

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from zhipuai import ZhipuAI

from . import config


class ChatZhipu(BaseChatModel):
    """智谱 GLM 聊天模型适配器。

    用法与普通 LangChain 模型一致：
        llm = ChatZhipu()
        llm.invoke("你好")
        for chunk in llm.stream("你好"):
            print(chunk.content, end="")
    """

    model_name: str = config.LLM_MODEL
    temperature: float = config.LLM_TEMPERATURE
    max_tokens: int = config.LLM_MAX_TOKENS
    timeout: int = config.REQUEST_TIMEOUT
    max_retries: int = 3
    api_key: Optional[str] = None

    # ---------------- 内部工具 ----------------

    def _make_client(self) -> ZhipuAI:
        """建一个 SDK 客户端。

        zhipuai 不同小版本对 timeout 参数的支持不一致，构造失败时降级为默认超时，
        宁可少一个优化，也不要因为版本差异让整条链起不来。
        """
        api_key = self.api_key or config.require_api_key()
        try:
            return ZhipuAI(api_key=api_key, timeout=self.timeout)
        except TypeError:
            return ZhipuAI(api_key=api_key)

    def _create(self, message_dicts: List[Dict[str, Any]], *, stop: Optional[List[str]] = None, stream: bool = False):
        """真正的 API 调用，带指数退避重试。

        智谱接口在并发高或网络抖动时会抛 HTTPError / 超时，
        这里统一重试 3 次，避免整条链因为一次网络问题失败。
        """
        client = self._make_client()
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model_name,
                    "messages": message_dicts,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "stream": stream,
                }
                if stop:
                    kwargs["stop"] = stop
                return client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 —— 网络层异常种类多，统一兜底
                last_error = exc
                if attempt == self.max_retries:
                    raise
                time.sleep(1.5 * attempt)
        raise RuntimeError(f"智谱接口调用失败：{last_error}")

    @staticmethod
    def _usage(usage: Any) -> Optional[UsageMetadata]:
        if usage is None:
            return None
        return UsageMetadata(
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage, "total_tokens", 0) or 0,
        )

    # ---------------- LangChain 要求的两个核心方法 ----------------

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """非流式调用：一次拿到完整回答。"""
        message_dicts = [_convert_message_to_dict(m) for m in messages]
        started = time.time()
        response = self._create(message_dicts, stop=stop, stream=False)

        answer = response.choices[0].message.content or ""
        message = AIMessage(
            content=answer,
            response_metadata={"model": self.model_name, "time_in_seconds": round(time.time() - started, 3)},
            usage_metadata=self._usage(getattr(response, "usage", None)),
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """流式调用：逐 token 返回，供 Streamlit 的 write_stream 使用。

        注意：这里必须自己累积 usage。参考实现里直接用了可能未赋值的变量，
        当接口不返回 usage 时会抛 NameError，所以下面用 None 兜底。
        """
        message_dicts = [_convert_message_to_dict(m) for m in messages]
        started = time.time()
        usage_metadata: Optional[UsageMetadata] = None

        for chunk_data in self._create(message_dicts, stop=stop, stream=True):
            usage_metadata = self._usage(getattr(chunk_data, "usage", None)) or usage_metadata
            delta = chunk_data.choices[0].delta
            content = getattr(delta, "content", None) or ""
            # 部分厂商会返回 None 的 delta，统一转成空串，避免下游 parser 报错
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=content))
            if run_manager and content:
                run_manager.on_llm_new_token(content, chunk=chunk)
            yield chunk

        # 结束块：只带元信息，会被上层合并进最终 AIMessage
        final = ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata={"model": self.model_name, "time_in_seconds": round(time.time() - started, 3)},
                usage_metadata=usage_metadata,
            )
        )
        if run_manager:
            run_manager.on_llm_new_token("", chunk=final)
        yield final

    @property
    def _llm_type(self) -> str:
        return "zhipuai"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"model_name": self.model_name, "temperature": self.temperature}


def _convert_message_to_dict(message: BaseMessage) -> Dict[str, Any]:
    """把 LangChain 消息对象转成智谱要求的 dict 格式。"""
    message_dict: Dict[str, Any] = {"content": message.content}
    if (name := message.name or message.additional_kwargs.get("name")) is not None:
        message_dict["name"] = name

    if isinstance(message, ChatMessage):
        message_dict["role"] = message.role
    elif isinstance(message, HumanMessage):
        message_dict["role"] = "user"
    elif isinstance(message, AIMessage):
        message_dict["role"] = "assistant"
    elif isinstance(message, SystemMessage):
        message_dict["role"] = "system"
    else:
        raise TypeError(f"不支持的消息类型：{type(message)}")
    return message_dict


def get_llm(**overrides: Any) -> ChatZhipu:
    """默认参数来自 config；测试时可用 get_llm(model_name="glm-4-plus") 覆盖。"""
    params: Dict[str, Any] = {
        "model_name": config.LLM_MODEL,
        "temperature": config.LLM_TEMPERATURE,
        "max_tokens": config.LLM_MAX_TOKENS,
        "timeout": config.REQUEST_TIMEOUT,
    }
    params.update(overrides)
    return ChatZhipu(**params)


if __name__ == "__main__":  # 手动冒烟测试：python -m src.llm
    model = get_llm()
    print("invoke:", model.invoke("用一句话介绍你自己"))
    print("stream:", end=" ")
    for piece in model.stream("数到三"):
        print(piece.content, end="", flush=True)
    print()
