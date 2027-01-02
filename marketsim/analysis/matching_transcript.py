"""Exact value representation shared by the golden and differential matching gates."""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields, is_dataclass
from decimal import Decimal
from typing import Any


class MatchingTranscript:
    @classmethod
    def value(cls, item: Any) -> Any:
        # Order.__eq__ only checks IDs. Retain all fields, traversal order,
        # decimal scale and binary64 representations instead.
        if isinstance(item, Decimal):
            return {"decimal": str(item)}
        if isinstance(item, float):
            return {"float_hex": item.hex()}
        if is_dataclass(item):
            return {
                "type": type(item).__name__,
                **{field.name: cls.value(getattr(item, field.name)) for field in fields(item)},
            }
        if isinstance(item, dict):
            return {str(key): cls.value(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [cls.value(value) for value in item]
        if item is None or type(item) in (str, int, bool):
            return item
        raise TypeError(f"Unspecified contract value: {type(item)}")

    @staticmethod
    def canonical(value: Any) -> bytes:
        """Preserve order and JSON types (unlike Python's True == 1)."""
        return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()

    @classmethod
    def digest(cls, value: Any) -> str:
        """Hash already encoded values, preserving sequence and decimal representation."""
        return hashlib.sha256(cls.canonical(value)).hexdigest()
