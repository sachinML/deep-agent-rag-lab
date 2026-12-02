
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


class ToolCallingFakeModel(FakeMessagesListChatModel):
    """Fake chat model that supports tool binding."""

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self


def test_tool_call_limit():
    """Verify that only one tool executes when run_limit=1."""

    calls = []

    @tool
    def test_tool() -> str:
        """A simple test tool."""
        calls.append("executed")
        return "success"

    model = ToolCallingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "test_tool",
                        "args": {},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "test_tool",
                        "args": {},
                        "id": "call_2",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Finished"),
        ]
    )

    agent = create_agent(
        model=model,
        tools=[test_tool],
        middleware=[
            ToolCallLimitMiddleware(
                run_limit=1,
                exit_behavior="end",
            )
        ],
    )

    result = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": "Run the tool twice"}
            ]
        }
    )

    assert len(calls) == 1
    assert calls[0] == "executed"
    assert result["messages"]
