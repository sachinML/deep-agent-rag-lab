
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage


def test_email_redaction():
    """Verify that email addresses are redacted before model invocation."""

    model = FakeMessagesListChatModel(
        responses=[
            AIMessage(content="Email received.")
        ]
    )

    agent = create_agent(
        model=model,
        tools=[],
        middleware=[
            PIIMiddleware(
                "email",
                strategy="redact",
                apply_to_input=True,
            )
        ],
    )

    result = agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "My email is rahul@example.com",
                }
            ]
        }
    )

    messages = result["messages"]

    # The email must not appear in the returned message history.
    assert "rahul@example.com" not in str(messages)

    # The agent must still return a response.
    assert messages[-1].content == "Email received."


class RecordingFakeModel(FakeMessagesListChatModel):
    """Records the messages actually received by the model."""

    received_messages: list | None = None

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.received_messages = list(messages)

        return super()._generate(
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )


def test_email_redacted_before_model_call():
    """Verify PII never reaches the LLM in its original form."""

    model = RecordingFakeModel(
        responses=[AIMessage(content="Email received.")]
    )

    agent = create_agent(
        model=model,
        tools=[],
        middleware=[
            PIIMiddleware(
                "email",
                strategy="redact",
                apply_to_input=True,
            )
        ],
    )

    agent.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "My email is rahul@example.com",
                }
            ]
        }
    )

    assert model.received_messages is not None

    model_input = " ".join(
        str(message.content)
        for message in model.received_messages
    )

    assert "rahul@example.com" not in model_input
    assert "My email is" in model_input
    assert "[REDACTED" in model_input
