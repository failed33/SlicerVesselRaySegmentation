"""Immutable request schemas shared by serving and worker entry points."""

from pydantic import BaseModel, ConfigDict


class FrozenParameters(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NoParameters(FrozenParameters):
    """An inference request with no caller-selectable parameters."""
