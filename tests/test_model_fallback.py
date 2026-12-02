
import pytest

from langchain.agents import create_agent
from langchain.agents.middleware import ModelFallbackMiddleware
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage


class TrackingFakeModel(FakeMessagesListChatModel):
    """Fake model that records calls and optionally fails."""

    calls: int = 0
    should_fail: bool = False

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls += 1

        if self.should_fail:
            raise RuntimeError("Simulated model failure")

        return super()._generate(
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )


def make_model(*, should_fail=False, response="Success"):
    return TrackingFakeModel(
        responses=[AIMessage(content=response)],
        should_fail=should_fail,
    )


def make_agent(primary, fallback):
    return create_agent(
        model=primary,
        tools=[],
        middleware=[
            ModelFallbackMiddleware(fallback),
        ],
    )


def test_primary_success():
    """Fallback should not execute when primary succeeds."""

    primary = make_model(response="Primary response")
    fallback = make_model(response="Fallback response")

    agent = make_agent(primary, fallback)
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Hello"}]}
    )

    assert result["messages"][-1].content == "Primary response"
    assert primary.calls == 1
    assert fallback.calls == 0


def test_primary_failure_uses_fallback():
    """Fallback should execute when primary fails."""

    primary = make_model(should_fail=True)
    fallback = make_model(response="Fallback response")

    agent = make_agent(primary, fallback)
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Hello"}]}
    )

    assert result["messages"][-1].content == "Fallback response"
    assert primary.calls == 1
    assert fallback.calls == 1


def test_both_models_fail():
    """An exception should propagate if both models fail."""

    primary = make_model(should_fail=True)
    fallback = make_model(should_fail=True)

    agent = make_agent(primary, fallback)

    with pytest.raises(RuntimeError, match="Simulated model failure"):
        agent.invoke(
            {"messages": [{"role": "user", "content": "Hello"}]}
        )

    assert primary.calls == 1
    assert fallback.calls == 1
