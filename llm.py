import json
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from openai import OpenAI
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionAssistantMessageParam,
    ChatCompletionFunctionToolParam,
    ChatCompletionMessageParam,
    ChatCompletionMessageToolCallParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionToolMessageParam,
    ChatCompletionToolUnionParam,
    ChatCompletionUserMessageParam,
)
from openai.types.shared_params.function_definition import FunctionDefinition

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class LLMTool:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class LLMToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    arguments_error: str | None = None


@dataclass
class LLMMessage:
    role: Role
    content: str = ""
    tool_call_id: str | None = None
    tool_calls: list[LLMToolCall] = field(default_factory=list)


@dataclass
class LLMResponse:
    content: str
    model: str
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    finish_reason: Literal["stop", "tool_calls", "length"] | None = None


class LLM(Protocol):
    def chat(
        self, messages: list[LLMMessage], tools: list[LLMTool], stream: bool = False
    ) -> LLMResponse: ...


class Qwen:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "qwen-plus",
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def chat(
        self, messages: list[LLMMessage], tools: list[LLMTool], stream: bool = False
    ) -> LLMResponse:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=self._to_openai_messages(messages),
            tools=self._to_openai_tools(tools),
        )

        return self._from_openai_response(completion)

    def _to_openai_tools(
        self, tools: list[LLMTool]
    ) -> list[ChatCompletionToolUnionParam]:
        openai_tools: list[ChatCompletionToolUnionParam] = []

        for tool in tools:
            function_def: FunctionDefinition = {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            }

            openai_tool: ChatCompletionFunctionToolParam = {
                "type": "function",
                "function": function_def,
            }

            openai_tools.append(openai_tool)

        return openai_tools

    def _from_openai_response(self, completion: ChatCompletion) -> LLMResponse:
        choice = completion.choices[0]
        message = choice.message

        tool_calls: list[LLMToolCall] = []

        if message.tool_calls:
            for call in message.tool_calls:
                if call.type != "function":  # ️⃣
                    continue
                raw_args = call.function.arguments or "{}"

                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError as e:
                    tool_calls.append(
                        LLMToolCall(
                            id=call.id,
                            name=call.function.name,
                            arguments={},
                            arguments_error=f"arguments is not valid JSON: {e.msg}",
                        )
                    )
                    continue

                if not isinstance(args, dict):
                    tool_calls.append(
                        LLMToolCall(
                            id=call.id,
                            name=call.function.name,
                            arguments={},
                            arguments_error=f"arguments must be an object, got {type(args).__name__}",
                        )
                    )
                    continue

                tool_calls.append(
                    LLMToolCall(id=call.id, name=call.function.name, arguments=args)
                )

        normalized_finish_reason: Literal["stop", "tool_calls", "length"] | None = None

        if choice.finish_reason == "stop":
            normalized_finish_reason = "stop"
        elif choice.finish_reason == "tool_calls":
            normalized_finish_reason = "tool_calls"
        elif choice.finish_reason == "length":
            normalized_finish_reason = "length"

        return LLMResponse(
            content=message.content or "",
            model=self.model,
            tool_calls=tool_calls,
            finish_reason=normalized_finish_reason,
        )

    def _to_openai_messages(
        self, messages: list[LLMMessage]
    ) -> list[ChatCompletionMessageParam]:
        result: list[ChatCompletionMessageParam] = []

        for msg in messages:
            if msg.role == "system":
                system_msg: ChatCompletionSystemMessageParam = {
                    "role": "system",
                    "content": msg.content,
                }
                result.append(system_msg)
            elif msg.role == "user":
                user_msg: ChatCompletionUserMessageParam = {
                    "role": "user",
                    "content": msg.content,
                }
                result.append(user_msg)
            elif msg.role == "assistant":
                assistant_msg: ChatCompletionAssistantMessageParam = {
                    "role": "assistant",
                    "content": msg.content,
                }
                assistant_tool_calls: list[ChatCompletionMessageToolCallParam] = []
                for call in msg.tool_calls:
                    openai_call: ChatCompletionMessageToolCallParam = {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(call.arguments, ensure_ascii=False),
                        },
                    }
                    assistant_tool_calls.append(openai_call)
                if assistant_tool_calls:
                    assistant_msg["tool_calls"] = assistant_tool_calls
                result.append(assistant_msg)
            else:
                if msg.tool_call_id is None:
                    raise ValueError("tool message requires tool_call_id")

                tool_msg: ChatCompletionToolMessageParam = {
                    "role": "tool",
                    "content": msg.content,
                    "tool_call_id": msg.tool_call_id,
                }
                result.append(tool_msg)

        return result
