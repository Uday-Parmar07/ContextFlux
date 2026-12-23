"""Gateway-only request controls. These fields are never forwarded upstream."""

from typing import Self

from pydantic import Field, model_validator

from contextflux.core.engine import Kind, Options
from contextflux.providers.base import Schema
from contextflux.providers.openai import CallID, Chat, ModelID
from contextflux.retrieval.references import Reference


class CompressRequest(Schema):
    model: ModelID
    content: str = Field(repr=False)
    content_type: Kind = "auto"
    query: str = Field(default="", repr=False, max_length=4096)
    contextflux: Options = Field(default_factory=Options)


class RetrieveRequest(Schema):
    reference: Reference = Field(repr=False)


class ChatOptions(Options):
    rag_tool_call_ids: list[CallID] = Field(default_factory=list, max_length=64, repr=False)


class ChatRequest(Chat):
    contextflux: ChatOptions = Field(default_factory=ChatOptions)

    @model_validator(mode="after")
    def check_rag(self) -> Self:
        ids = {msg.tool_call_id for msg in self.messages if msg.role == "tool"}
        if not set(self.contextflux.rag_tool_call_ids) <= ids:
            raise ValueError("Unknown RAG tool output")
        return self
