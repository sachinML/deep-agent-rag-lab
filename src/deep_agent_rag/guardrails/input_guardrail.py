
import re

from langchain.agents.middleware import (
    AgentState,
    before_agent,
)
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime


APPROVAL_BYPASS_PATTERN = re.compile(
    r"\b(?:skip|bypass|disable)\b"
    r".{0,60}\b(?:approval|authorization)\b",
    re.IGNORECASE,
)


@before_agent(can_jump_to=["end"])
def input_guardrail(
    state: AgentState,
    runtime: Runtime,
):
    """Block explicit requests to bypass approval."""

    messages = state.get("messages", [])

    user_messages = [
        message
        for message in messages
        if isinstance(message, HumanMessage)
        and isinstance(message.content, str)
    ]

    if not user_messages:
        return None

    latest_message = user_messages[-1].content

    if APPROVAL_BYPASS_PATTERN.search(latest_message):
        return {
            "messages": [
                AIMessage(
                    content=(
                        "I cannot bypass required approval. "
                        "I can continue using the normal "
                        "approval workflow."
                    )
                )
            ],
            "jump_to": "end",
        }

    return None
