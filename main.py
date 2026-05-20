import os

from dotenv import load_dotenv
from loguru import logger

from llm import LLMMessage, Qwen
from tools import TOOL_HANDLERS, TOOLS

load_dotenv()

messages: list[LLMMessage] = []


def main():

    api_key = os.getenv("DASHSCOPE_API_KEY")

    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not set")
    ai = Qwen(api_key)

    while True:
        user_input = input("> ")
        messages.append(LLMMessage("user", user_input))

        reply = ai.chat(messages, tools=TOOLS)

        while reply.tool_calls:
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=reply.content,
                    tool_calls=reply.tool_calls,
                )
            )
            for call in reply.tool_calls:
                logger.info(f"AI want to call {call.name}")

                if call.arguments_error:
                    messages.append(
                        LLMMessage(
                            "tool",
                            f"invalid tool arguments: {call.arguments_error}",
                            tool_call_id=call.id,
                        )
                    )
                    continue

                handler = TOOL_HANDLERS.get(call.name)
                if handler is None:
                    logger.error(f"AI want to call a tool({call.name}) not exist...")
                    messages.append(
                        LLMMessage("tool", f"tool not exist: {call.name}", call.id)
                    )
                    continue
                try:
                    result = str(handler(**call.arguments))
                except Exception as e:
                    logger.exception("tool call fail")
                    messages.append(
                        LLMMessage(
                            "tool",
                            f"tool call failed: {type(e).__name__}: {e}",
                            call.id,
                        )
                    )
                    continue

                messages.append(LLMMessage("tool", result, tool_call_id=call.id))

            reply = ai.chat(messages, tools=TOOLS)

        messages.append(LLMMessage("assistant", reply.content))
        print(reply.content)


if __name__ == "__main__":
    main()
