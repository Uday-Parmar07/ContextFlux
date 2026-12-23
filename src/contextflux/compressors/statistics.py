"""Bounded, type-aware statistics for flat JSON objects, independent of tokenization."""

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, localcontext
from statistics import median

from contextflux.compressors.policy import DEFAULT_POLICY, CompressionPolicy

Scalar = str | Decimal | int | bool | None
Row = dict[str, Scalar]


@dataclass(frozen=True, repr=False)
class NumericStats:
    count: int
    mean: Decimal
    stddev: Decimal
    median: Decimal
    mad: Decimal
    minimum: Decimal
    maximum: Decimal


@dataclass(frozen=True, repr=False)
class FieldStats:
    present: int
    missing: int
    types: Counter[str]
    unique: int
    frequencies: Counter[tuple[str, Scalar]]
    numeric: NumericStats | None
    categorical: bool


@dataclass(frozen=True, repr=False)
class ArrayStats:
    count: int
    fields: dict[str, FieldStats]


def number(spelling: str) -> Decimal:
    """Reject extreme numbers before arithmetic. Original lexemes stay in the codec."""
    if len(spelling) > 128:
        raise ValueError("Numeric literal too long")
    value = Decimal(spelling)
    if not value.is_finite() or abs(value.as_tuple().exponent) > 128:
        raise ValueError("Unsupported numeric scale")
    return value


def _precision(values: list[Decimal]) -> int:
    # Cover aligned coefficients, their squares, count digits and guard digits.
    if any(
        not x.is_finite() or len(x.as_tuple().digits) > 128 or abs(x.as_tuple().exponent) > 128
        for x in values
    ):
        raise ValueError("Numeric analysis limit")
    return max(
        50,
        2 * (max(x.adjusted() for x in values) - min(x.as_tuple().exponent for x in values) + 1)
        + 32,
    )


def numeric_stats(values: list[Decimal]) -> NumericStats:
    """Compute population moments with decimal guard digits and exact order statistics."""
    if not values or len(values) > 16384 or any(type(x) is not Decimal for x in values):
        raise ValueError("Expected bounded nonempty Decimal observations")
    with localcontext() as ctx:
        ctx.prec = _precision(values)
        n = len(values)
        mean = sum(values, Decimal(0)) / n
        spread = (sum((x - mean) ** 2 for x in values) / n).sqrt()
        center = median(values)
        return NumericStats(
            n,
            mean,
            spread,
            center,
            median([abs(x - center) for x in values]),
            min(values),
            max(values),
        )


def z_score(value: Decimal, stats: NumericStats, *, min_samples: int = 8) -> Decimal:
    """Signed standard score. Insufficient support and constant columns yield zero."""
    if stats.count < min_samples or not stats.stddev:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = _precision([stats.minimum, stats.maximum, value])
        return (value - stats.mean) / stats.stddev


def modified_z_score(value: Decimal, stats: NumericStats, *, min_samples: int = 8) -> Decimal:
    """Signed robust score. A zero MAD disables this signal, leaving ordinary Z available."""
    if stats.count < min_samples or not stats.mad:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = _precision([stats.minimum, stats.maximum, value])
        return Decimal("0.67448975") * (value - stats.median) / stats.mad


def is_identifier(key: str) -> bool:
    normalized = key.casefold()
    return (
        normalized in {"id", "uuid", "guid", "key", "identifier", "sku", "token", "code"}
        or normalized.endswith(("_id", "_key", "_uuid", "_code", "identifier", "-id"))
        or key.endswith(("Id", "ID"))
    )


def _kind(value: Scalar) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if type(value) is int:
        if value.bit_length() > 426:
            raise ValueError("Integer analysis limit")
        return "number"
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Expected finite values")
        return "number"
    if isinstance(value, str):
        return "string"
    raise ValueError("Expected flat JSON scalar values")


def analyze(rows: list[Row], policy: CompressionPolicy = DEFAULT_POLICY) -> ArrayStats:
    """Count typed values without conflating true with 1, or absence with null."""
    if len(rows) > policy.max_records:
        raise ValueError("Too many rows")
    keys: set[str] = set()
    for row in rows:
        if len(row) > policy.max_fields:
            raise ValueError("Too many fields")
        keys.update(row)
        if len(keys) > policy.max_fields:
            raise ValueError("Too many distinct fields")
    fields = {}
    for key in sorted(keys):
        values = [row[key] for row in rows if key in row]
        types = Counter(map(_kind, values))
        frequencies = Counter((_kind(v), v) for v in values)
        nums = [Decimal(v) for v in values if type(v) is int or isinstance(v, Decimal)]
        observed = len(values) - types["null"]
        distinct = len(frequencies) - int(types["null"] > 0)
        categorical = (
            not is_identifier(key)
            and not nums
            and observed >= policy.min_samples
            and 1 < distinct <= policy.max_categories
            and distinct / observed <= policy.max_category_ratio
        )
        fields[key] = FieldStats(
            len(values),
            len(rows) - len(values),
            types,
            len(frequencies),
            frequencies,
            numeric_stats(nums) if nums else None,
            categorical,
        )
    return ArrayStats(len(rows), fields)


def rarity(value: Scalar, stats: FieldStats) -> float:
    """Return one minus empirical non-null frequency for eligible categories."""
    if value is None or not stats.categorical:
        return 0.0
    return 1 - stats.frequencies[_kind(value), value] / (stats.present - stats.types["null"])
