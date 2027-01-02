"""Exact Python/Rust boundary tests; Rust is optional in the normal test suite."""

from __future__ import annotations

import json
import random
import struct
import subprocess
import sys
from decimal import Context, Decimal, InvalidOperation, localcontext
from pathlib import Path
from types import ModuleType

import pytest

from marketsim.market.price import Price
from marketsim.native.numeric import NativeNumericBridge, NumericBatch
from marketsim.utils.distributed_ids import CHILD_FLAG, MAX_SIGNED_BIGINT, MarketChildIds


@pytest.fixture(scope="module")
def native_bridge() -> NativeNumericBridge:
    bridge = NativeNumericBridge.load_optional()
    if bridge is None:
        pytest.skip("Optional daedalus_native extension is not installed")
    return bridge


class ContractVectors:
    """Compare wire values instead of Decimal equality or NaN equality."""

    @staticmethod
    def extremes() -> NumericBatch:
        # Distinguish adjacent identifiers beyond binary64's exact range,
        # market-owned children, and the maximum database-compatible identity.
        allocator = MarketChildIds(7)
        bits = (
            0,
            1,
            0x8000000000000000,
            0x8000000000000001,
            0x7FEFFFFFFFFFFFFF,
            0xFFEFFFFFFFFFFFFF,
            0x7FF0000000000000,
            0xFFF0000000000000,
            0x7FF8000000000042,
            0xFFF8000000000043,
            0x7FF0000000000001,
        )
        return NumericBatch(
            ids=(
                None,
                0,
                (1 << 53),
                (1 << 53) + 1,
                CHILD_FLAG,
                allocator.next_child(),
                MAX_SIGNED_BIGINT,
            ),
            integers=(-(1 << 63), -1, 0, 1, MAX_SIGNED_BIGINT, None),
            decimals=(
                None,
                Price(Decimal("100.01")),
                Decimal("100.005"),
                Decimal("0"),
                Decimal("-0.000"),
                Decimal("0E+4"),
                Decimal("1.230000"),
                Decimal("1.23"),
                Decimal("-1E-10000"),
                Decimal("9" * 300 + ".123456789000"),
                Decimal("1E+10000"),
            ),
            binary64=(None, *(struct.unpack(">d", struct.pack(">Q", value))[0] for value in bits)),
        )

    @staticmethod
    def matching_transcript() -> NumericBatch:
        fixture = Path(__file__).with_name("native_matching_contract_v1.json")
        golden = json.loads(fixture.read_text(encoding="utf-8"))
        integers, ids, decimals, binary64 = [], [], [], []

        def visit(item: object) -> None:
            if type(item) is int:
                integers.append(item)
                if item >= 0:
                    ids.append(item)
            elif isinstance(item, list):
                for value in item:
                    visit(value)
            elif isinstance(item, dict):
                if set(item) == {"decimal"}:
                    decimals.append(Decimal(item["decimal"]))
                elif set(item) == {"float_hex"}:
                    binary64.append(float.fromhex(item["float_hex"]))
                else:
                    for value in item.values():
                        visit(value)

        visit(golden)
        assert any(value >= CHILD_FLAG for value in ids)
        assert Decimal("100.005") in decimals
        assert float("inf") in binary64 and -float("inf") in binary64
        return NumericBatch(tuple(ids), tuple(integers), tuple(decimals), tuple(binary64))

    @staticmethod
    def randomized() -> NumericBatch:
        # Local test data generator, not a simulator stream or global RNG.
        rng = random.Random(631)
        return NumericBatch(
            ids=tuple(rng.getrandbits(63) for _ in range(256)),
            integers=tuple(rng.randrange(-(1 << 63), 1 << 63) for _ in range(256)),
            decimals=tuple(
                Decimal(
                    (
                        rng.randrange(2),
                        tuple(rng.randrange(10) for _ in range(90)),
                        rng.randrange(-1000, 1000),
                    )
                )
                for _ in range(256)
            ),
            binary64=tuple(
                struct.unpack(">d", struct.pack(">Q", rng.getrandbits(64)))[0] for _ in range(256)
            ),
        )


@pytest.mark.parametrize("vector", ["extremes", "matching_transcript", "randomized"])
def test_python_numeric_roundtrip(vector: str) -> None:
    batch = getattr(ContractVectors, vector)()
    wire = batch.to_wire()
    with localcontext(Context(prec=3, Emin=-8, Emax=8, traps=[])):
        assert NumericBatch.from_wire(wire).to_wire() == wire


@pytest.mark.parametrize("vector", ["extremes", "matching_transcript", "randomized"])
def test_native_numeric_roundtrip(vector: str, native_bridge: NativeNumericBridge) -> None:
    batch = getattr(ContractVectors, vector)()
    wire = batch.to_wire()
    with localcontext(Context(prec=3, Emin=-8, Emax=8, traps=[])):
        assert native_bridge.module.roundtrip_numeric_v1(wire) == wire
        assert native_bridge.roundtrip(batch).to_wire() == wire


def test_empty_groups() -> None:
    assert NumericBatch.from_wire(((), (), (), ())) == NumericBatch()


def test_native_empty_groups(native_bridge: NativeNumericBridge) -> None:
    assert native_bridge.roundtrip(NumericBatch()) == NumericBatch()


@pytest.mark.parametrize(
    ("batch", "error"),
    [
        (NumericBatch(ids=(True,)), TypeError),
        (NumericBatch(ids=(-1,)), OverflowError),
        (NumericBatch(ids=(1 << 63,)), OverflowError),
        (NumericBatch(ids=(1.0,)), TypeError),
        (NumericBatch(integers=(1 << 63,)), OverflowError),
        (NumericBatch(integers=(-(1 << 63) - 1,)), OverflowError),
        (NumericBatch(integers=(False,)), TypeError),
        (NumericBatch(decimals=(1.0,)), TypeError),
        (NumericBatch(decimals=(Decimal("NaN"),)), ValueError),
        (NumericBatch(decimals=(Decimal("Infinity"),)), ValueError),
        (NumericBatch(binary64=(1,)), TypeError),
        (NumericBatch(ids=[1]), TypeError),
    ],
)
def test_invalid_python_values(batch: NumericBatch, error: type[Exception]) -> None:
    with pytest.raises(error):
        batch.to_wire()


# Both decoders must reject malformed values; the native test bypasses the
# Python encoder to verify the extension independently.
INVALID_WIRES = [
    ([], TypeError),
    (((), (), ()), ValueError),
    (([], (), (), ()), TypeError),
    (((True,), (), (), ()), TypeError),
    (((-1,), (), (), ()), OverflowError),
    ((((1 << 63),), (), (), ()), OverflowError),
    (((1.0,), (), (), ()), TypeError),
    (((), (False,), (), ()), TypeError),
    (((), (-(1 << 63) - 1,), (), ()), OverflowError),
    (((), (1 << 63,), (), ()), OverflowError),
    (((), (), ((True, "1", 0),), ()), TypeError),
    (((), (), ((2, "1", 0),), ()), OverflowError),
    (((), (), ((0, "01", 0),), ()), ValueError),
    (((), (), ((0, "", 0),), ()), ValueError),
    (((), (), ((0, "١", 0),), ()), ValueError),
    (((), (), ((0, "-1", 0),), ()), ValueError),
    (((), (), ((0, b"1", 0),), ()), TypeError),
    (((), (), ((0, "1", False),), ()), TypeError),
    (((), (), ((0, "1", 1 << 63),), ()), OverflowError),
    (((), (), ((0, "1"),), ()), ValueError),
    (((), (), ([0, "1", 0],), ()), TypeError),
    (((), (), (), (-1,)), OverflowError),
    (((), (), (), (1 << 64,)), OverflowError),
    (((), (), (), (True,)), TypeError),
    (((), (), (), (1.0,)), TypeError),
]


@pytest.mark.parametrize(("wire", "error"), INVALID_WIRES)
def test_invalid_wire_python(wire: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        NumericBatch.from_wire(wire)


@pytest.mark.parametrize(("wire", "error"), INVALID_WIRES)
def test_invalid_wire_native(
    wire: object, error: type[Exception], native_bridge: NativeNumericBridge
) -> None:
    with pytest.raises(error):
        native_bridge.module.roundtrip_numeric_v1(wire)


def test_decimal_outside_python_representation() -> None:
    with localcontext(Context(traps=[])), pytest.raises(InvalidOperation):
        NumericBatch.from_wire(((), (), ((0, "1", (1 << 63) - 1),), ()))


def test_optional_extension_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "daedalus_native", None)
    assert NativeNumericBridge.load_optional() is None
    with pytest.raises(RuntimeError, match="not installed"):
        NativeNumericBridge.require()
    assert NumericBatch(ids=(101,)).to_wire() == ((101,), (), (), ())


def test_import_error_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(name: str) -> ModuleType:
        raise ModuleNotFoundError("missing native runtime", name="native_runtime_dependency")

    monkeypatch.setattr("marketsim.native.numeric.importlib.import_module", broken)
    with pytest.raises(ModuleNotFoundError, match="missing native runtime"):
        NativeNumericBridge.load_optional()


@pytest.mark.parametrize(
    ("abi", "contract", "operation"),
    [(2, 1, True), (1, 2, True), (True, 1, True), (1, 1, False)],
)
def test_incompatible_extension(
    monkeypatch: pytest.MonkeyPatch, abi: int, contract: int, operation: bool
) -> None:
    module = ModuleType("daedalus_native")
    module.ABI_VERSION = abi
    module.NUMERIC_CONTRACT_VERSION = contract
    if operation:
        module.roundtrip_numeric_v1 = lambda wire: wire
    monkeypatch.setitem(sys.modules, "daedalus_native", module)
    with pytest.raises(RuntimeError, match="daedalus_native"):
        NativeNumericBridge.load_optional()


def test_corrupt_roundtrip_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("daedalus_native")
    module.ABI_VERSION = module.NUMERIC_CONTRACT_VERSION = 1
    module.roundtrip_numeric_v1 = lambda wire: ((102,), (), (), ())
    monkeypatch.setitem(sys.modules, "daedalus_native", module)
    with pytest.raises(RuntimeError, match="changed numeric values"):
        NativeNumericBridge.require().roundtrip(NumericBatch(ids=(101,)))


def test_reference_matcher_does_not_import_extension(tmp_path: Path) -> None:
    # Even an installed but unusable extension must not affect Python execution.
    # Run the existing golden contract in a fresh interpreter, with a poison
    # module before any installed wheel on the module search path.
    (tmp_path / "daedalus_native.py").write_text(
        'raise RuntimeError("native import must be explicit")\n', encoding="utf-8"
    )
    root = Path(__file__).resolve().parents[2]
    script = (
        "import sys; "
        f"sys.path.insert(0, {str(tmp_path)!r}); "
        "from tests.market.test_native_matching_contract import test_native_matching_contract_reference; "
        "from marketsim.native.numeric import NumericBatch; "
        "test_native_matching_contract_reference('continuous'); "
        "test_native_matching_contract_reference('discrete'); "
        "assert 'daedalus_native' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", script], cwd=root, check=True, timeout=120)
