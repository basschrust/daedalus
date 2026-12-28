"""Lossless numeric interchange; not a matching or decision backend.

The wire contract carries values, never live Python agent, book or RNG objects.
Its only native operation in v1 is a checked round trip.
"""

from __future__ import annotations

import importlib
import struct
from dataclasses import dataclass
from decimal import Context, Decimal, InvalidOperation
from types import ModuleType

# The wire format is independent of host byte order and decimal context.
# Each group preserves ordering and nulls; group lengths need not be equal.
type DecimalWire = tuple[int, str, int]
type NumericWire = tuple[
    tuple[int | None, ...],
    tuple[int | None, ...],
    tuple[DecimalWire | None, ...],
    tuple[int | None, ...],
]


@dataclass(frozen=True)
class NumericBatch:
    """Detached scalar values, with identifiers separate from signed integers."""

    ids: tuple[int | None, ...] = ()
    integers: tuple[int | None, ...] = ()
    decimals: tuple[Decimal | None, ...] = ()
    binary64: tuple[float | None, ...] = ()

    @staticmethod
    def _tuple(value: object, *, field: str) -> None:
        if type(value) is not tuple:
            raise TypeError(f"{field} must be a tuple")

    @staticmethod
    def _integer(value: int, *, minimum: int, maximum: int, field: str) -> int:
        # bool is an int subclass; coercion would lose the wire type.
        if type(value) is not int:
            raise TypeError(f"{field} must be an exact int")
        if not minimum <= value <= maximum:
            raise OverflowError(f"{field} outside the interchange range")
        return value

    @staticmethod
    def _pack_decimal(value: Decimal) -> DecimalWire:
        # Price is a Decimal subclass. Strip the type, not any precision.
        if not isinstance(value, Decimal):
            raise TypeError("decimal field must be a Decimal")
        if not Decimal.is_finite(value):
            raise ValueError("decimal field must be finite")
        parts = Decimal.as_tuple(value)
        return (
            parts.sign,
            "".join(str(digit) for digit in parts.digits),
            NumericBatch._integer(
                parts.exponent,
                minimum=-(1 << 63),
                maximum=(1 << 63) - 1,
                field="decimal exponent",
            ),
        )

    @staticmethod
    def _unpack_decimal(value: DecimalWire) -> Decimal:
        NumericBatch._tuple(value, field="decimal")
        sign, digits, exponent = value
        NumericBatch._integer(sign, minimum=0, maximum=1, field="decimal sign")
        NumericBatch._integer(
            exponent,
            minimum=-(1 << 63),
            maximum=(1 << 63) - 1,
            field="decimal exponent",
        )
        if type(digits) is not str:
            raise TypeError("decimal coefficient must be an exact str")
        if not digits or not digits.isascii() or not digits.isdecimal():
            raise ValueError("decimal coefficient must contain ASCII digits")
        if len(digits) > 1 and digits.startswith("0"):
            raise ValueError("decimal coefficient must not have leading zeros")
        # Construct exactly, without quantize, normalize, float or ambient
        # context rounding. Unrepresentable Decimal values must fail.
        result = Decimal(
            (sign, tuple(ord(digit) - 48 for digit in digits), exponent),
            context=Context(traps=[InvalidOperation]),
        )
        if NumericBatch._pack_decimal(result) != value:
            raise ValueError("decimal tuple is not exactly representable")
        return result

    @staticmethod
    def _pack_float(value: float) -> int:
        if type(value) is not float:
            raise TypeError("binary64 field must be an exact float")
        return struct.unpack(">Q", struct.pack(">d", value))[0]

    def to_wire(self) -> NumericWire:
        """Encode without arithmetic or implicit numeric coercion."""
        for field in ("ids", "integers", "decimals", "binary64"):
            self._tuple(getattr(self, field), field=field)
        return (
            tuple(
                None
                if value is None
                else self._integer(
                    value,
                    minimum=0,
                    maximum=(1 << 63) - 1,
                    field="id",
                )
                for value in self.ids
            ),
            tuple(
                None
                if value is None
                else self._integer(
                    value,
                    minimum=-(1 << 63),
                    maximum=(1 << 63) - 1,
                    field="integer",
                )
                for value in self.integers
            ),
            tuple(None if value is None else self._pack_decimal(value) for value in self.decimals),
            tuple(None if value is None else self._pack_float(value) for value in self.binary64),
        )

    @staticmethod
    def from_wire(wire: NumericWire) -> NumericBatch:
        """Decode a checked wire value; never trust a returned native payload."""
        NumericBatch._tuple(wire, field="numeric batch")
        ids, integers, decimals, binary64 = wire
        for field, group in zip(("ids", "integers", "decimals", "binary64"), wire, strict=True):
            NumericBatch._tuple(group, field=field)
        return NumericBatch(
            ids=tuple(
                None
                if value is None
                else NumericBatch._integer(
                    value,
                    minimum=0,
                    maximum=(1 << 63) - 1,
                    field="id",
                )
                for value in ids
            ),
            integers=tuple(
                None
                if value is None
                else NumericBatch._integer(
                    value,
                    minimum=-(1 << 63),
                    maximum=(1 << 63) - 1,
                    field="integer",
                )
                for value in integers
            ),
            decimals=tuple(
                None if value is None else NumericBatch._unpack_decimal(value) for value in decimals
            ),
            binary64=tuple(
                None
                if value is None
                else struct.unpack(
                    ">d",
                    struct.pack(
                        ">Q",
                        NumericBatch._integer(
                            value,
                            minimum=0,
                            maximum=(1 << 64) - 1,
                            field="binary64 bits",
                        ),
                    ),
                )[0]
                for value in binary64
            ),
        )


@dataclass(frozen=True)
class NativeNumericBridge:
    """An explicitly loaded optional extension, never auto-selected by workers."""

    module: ModuleType

    @staticmethod
    def load_optional() -> NativeNumericBridge | None:
        try:
            module = importlib.import_module("daedalus_native")
        except ModuleNotFoundError as error:
            if error.name == "daedalus_native":
                return None
            raise
        # A present but incompatible or broken extension is a configuration
        # error when explicitly requested, not a reason to silently fall back.
        for field in ("ABI_VERSION", "NUMERIC_CONTRACT_VERSION"):
            version = getattr(module, field, None)
            if type(version) is not int or version != 1:
                raise RuntimeError(f"Incompatible daedalus_native {field}: {version!r}")
        if not callable(getattr(module, "roundtrip_numeric_v1", None)):
            raise RuntimeError("daedalus_native lacks roundtrip_numeric_v1")
        return NativeNumericBridge(module)

    @staticmethod
    def require() -> NativeNumericBridge:
        bridge = NativeNumericBridge.load_optional()
        if bridge is None:
            raise RuntimeError("Optional daedalus_native extension is not installed")
        return bridge

    def roundtrip(self, batch: NumericBatch) -> NumericBatch:
        """Invoke the Rust contract only on explicit request."""
        wire = batch.to_wire()
        decoded = NumericBatch.from_wire(self.module.roundtrip_numeric_v1(wire))
        if decoded.to_wire() != wire:
            raise RuntimeError("daedalus_native changed numeric values during round trip")
        return decoded
