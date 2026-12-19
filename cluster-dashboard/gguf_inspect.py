#!/usr/bin/env python3
"""Pure GGUF metadata/tensor inspector for memory admission.

This module is deliberately stdlib-only and side-effect free: it reads GGUF
headers and tensor metadata (v2/v3, explicit little-endian decoding) and
derives exact tensor byte sizes from the declared dimensions and GGML types.
It never guesses or fabricates tensor/layer sizes.  Malformed or unsupported
files return ``GGUFInfo(ok=False, ...)`` instead of raising through library
callers; ``inspect_gguf_strict`` is available when an exception is preferred.

Layer grouping:
  * ``blk.<n>.*`` tensors (including MoE expert tensors such as
    ``blk.<n>.ffn_*_exps.weight``) are grouped into layer ``n``.
  * ``token_embd`` / embedding tensors are tracked separately.
  * ``output`` / ``lm_head`` tensors are tracked separately.
  * non-block norm tensors and any other unclassified tensors are tracked
    separately so callers can decide where they are placed.

The module also supports explicit test tables via ``ModelSizeTable`` and the
``size_table_from_*`` helpers.  Those tables still contain only caller-supplied
sizes; no values are invented.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO, Mapping, Sequence

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = frozenset({2, 3})
DEFAULT_ALIGNMENT = 32
MIB = 1024.0 * 1024.0

# GGML type -> (elements per block, bytes per block).  Mirrors ggml's
# GGML_QUANT_SIZES / type_traits table.  Unknown types are rejected rather
# than approximated.
GGML_QUANT_SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),  # F32
    1: (1, 2),  # F16
    2: (32, 18),  # Q4_0
    3: (32, 20),  # Q4_1
    6: (32, 22),  # Q5_0
    7: (32, 24),  # Q5_1
    8: (32, 34),  # Q8_0
    9: (32, 36),  # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),  # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),  # I8
    25: (1, 2),  # I16
    26: (1, 4),  # I32
    27: (1, 8),  # I64
    28: (1, 8),  # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),  # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),  # MXFP4
    40: (64, 36),  # NVFP4
    41: (128, 18),  # Q1_0
    42: (64, 18),  # Q2_0
}

GGML_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
    40: "NVFP4",
    41: "Q1_0",
    42: "Q2_0",
}

FILE_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "IQ2_XXS",
    16: "IQ2_XS",
    17: "IQ3_XXS",
    18: "IQ1_S",
    19: "IQ4_NL",
    20: "IQ3_S",
    21: "IQ2_S",
    22: "IQ4_XS",
    23: "IQ1_M",
    24: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
    38: "MXFP4",
}

_GTYPE_UINT8 = 0
_GTYPE_INT8 = 1
_GTYPE_UINT16 = 2
_GTYPE_INT16 = 3
_GTYPE_UINT32 = 4
_GTYPE_INT32 = 5
_GTYPE_FLOAT32 = 6
_GTYPE_BOOL = 7
_GTYPE_STRING = 8
_GTYPE_ARRAY = 9
_GTYPE_UINT64 = 10
_GTYPE_INT64 = 11
_GTYPE_FLOAT64 = 12

_FIXED_VALUE_SIZES: dict[int, int] = {
    _GTYPE_UINT8: 1,
    _GTYPE_INT8: 1,
    _GTYPE_BOOL: 1,
    _GTYPE_UINT16: 2,
    _GTYPE_INT16: 2,
    _GTYPE_UINT32: 4,
    _GTYPE_INT32: 4,
    _GTYPE_FLOAT32: 4,
    _GTYPE_UINT64: 8,
    _GTYPE_INT64: 8,
    _GTYPE_FLOAT64: 8,
}

_MAX_KV_COUNT = 1_000_000
_MAX_TENSOR_COUNT = 1_000_000
_MAX_DIMS = 8
_MAX_STRING_BYTES = 64 * 1024 * 1024
_MAX_ARRAY_ELEMENTS = 50_000_000
_MAX_ELEMENT_PRODUCT = 1 << 62

_BLK_RE = re.compile(r"(?:^|[.])blk\.(\d+)\.")
_EMBED_RE = re.compile(
    r"(?:token_embd|tok_embeddings|embed_tokens|word_embeddings)(?:\.weight)?$",
    re.IGNORECASE,
)
_OUTPUT_RE = re.compile(r"(?:^|[./])(?:output|lm_head)\.weight$", re.IGNORECASE)
_EXPERT_RE = re.compile(
    r"(?:_exps(?:\.|$)|experts?(?:\.|$)|\.ffn_(?:gate|up|down)\.\d+\.)",
    re.IGNORECASE,
)
_NEXTN_RE = re.compile(r"(?:^|[._])nextn(?:[._]|$)", re.IGNORECASE)


class GGUFInspectError(ValueError):
    """Raised when a GGUF file cannot be inspected safely."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    type_name: str
    offset: int
    nbytes: int
    role: str
    layer: int | None
    is_expert: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dims": list(self.dims),
            "ggml_type": self.ggml_type,
            "type_name": self.type_name,
            "offset": self.offset,
            "nbytes": self.nbytes,
            "mib": round(self.nbytes / MIB, 6),
            "role": self.role,
            "layer": self.layer,
            "is_expert": self.is_expert,
        }


@dataclass(frozen=True)
class ModelSizeTable:
    """Exact per-layer and non-layer weight bytes for admission checks.

    ``layer_bytes`` contains only transformer block tensors (``blk.<n>.*``).
    Embedding/output/norm/other bytes are kept separate and placed explicitly
    by the admission controller (embedding on the first slot, output/global
    norm/other on the last slot).
    """

    layer_bytes: tuple[int, ...] = ()
    embedding_bytes: int = 0
    output_bytes: int = 0
    norm_bytes: int = 0
    other_bytes: int = 0
    moe: bool | None = None
    architecture: str | None = None
    expert_bytes: int = 0
    source: str = "explicit"

    def __post_init__(self) -> None:
        layers = tuple(int(value) for value in self.layer_bytes)
        if any(value < 0 for value in layers):
            raise ValueError("layer_bytes must be non-negative")
        object.__setattr__(self, "layer_bytes", layers)
        for name in ("embedding_bytes", "output_bytes", "norm_bytes", "other_bytes", "expert_bytes"):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, value)

    @property
    def n_layers(self) -> int:
        return len(self.layer_bytes)

    @property
    def total_bytes(self) -> int:
        return int(sum(self.layer_bytes)) + (
            self.embedding_bytes
            + self.output_bytes
            + self.norm_bytes
            + self.other_bytes
        )

    @property
    def total_mib(self) -> float:
        return self.total_bytes / MIB

    @property
    def layer_sizes_mib(self) -> tuple[float, ...]:
        return tuple(value / MIB for value in self.layer_bytes)

    def as_dict(self, *, include_layers: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "source": self.source,
            "n_layers": self.n_layers,
            "layer_bytes": list(self.layer_bytes),
            "layer_sizes_mib": [round(value, 6) for value in self.layer_sizes_mib],
            "embedding_bytes": self.embedding_bytes,
            "output_bytes": self.output_bytes,
            "norm_bytes": self.norm_bytes,
            "other_bytes": self.other_bytes,
            "expert_bytes": self.expert_bytes,
            "total_bytes": self.total_bytes,
            "total_mib": round(self.total_mib, 6),
            "moe": self.moe,
            "architecture": self.architecture,
        }
        if not include_layers:
            data.pop("layer_bytes", None)
            data.pop("layer_sizes_mib", None)
        return data

    def with_non_layer(
        self,
        *,
        embedding_bytes: int | None = None,
        output_bytes: int | None = None,
        norm_bytes: int | None = None,
        other_bytes: int | None = None,
    ) -> "ModelSizeTable":
        return replace(
            self,
            embedding_bytes=self.embedding_bytes if embedding_bytes is None else int(embedding_bytes),
            output_bytes=self.output_bytes if output_bytes is None else int(output_bytes),
            norm_bytes=self.norm_bytes if norm_bytes is None else int(norm_bytes),
            other_bytes=self.other_bytes if other_bytes is None else int(other_bytes),
        )


@dataclass(frozen=True)
class GGUFInfo:
    ok: bool
    path: str
    error: str | None = None
    version: int | None = None
    tensor_count: int = 0
    kv_count: int = 0
    architecture: str | None = None
    quant: str | None = None
    alignment: int = DEFAULT_ALIGNMENT
    n_layers: int = 0
    transformer_blocks: int = 0
    prediction_blocks: int = 0
    prediction_layers: tuple[int, ...] = ()
    layer_bytes: tuple[int, ...] = ()
    layer_expert_bytes: tuple[int, ...] = ()
    embedding_bytes: int = 0
    output_bytes: int = 0
    norm_bytes: int = 0
    other_bytes: int = 0
    total_bytes: int = 0
    file_size_bytes: int = 0
    data_offset: int = 0
    data_truncated: bool = False
    moe: bool | None = None
    expert_count: int | None = None
    context_length: int | None = None
    block_count: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tensors: tuple[TensorInfo, ...] = ()

    @property
    def layer_sizes_mib(self) -> tuple[float, ...]:
        return tuple(value / MIB for value in self.layer_bytes)

    @property
    def layer_tensor_bytes(self) -> tuple[int, ...]:
        return self.layer_bytes

    @property
    def weight_bytes(self) -> int:
        return self.total_bytes

    @property
    def weight_mib(self) -> float:
        return self.total_bytes / MIB

    @property
    def layer_expert_mib(self) -> tuple[float, ...]:
        return tuple(value / MIB for value in self.layer_expert_bytes)

    @property
    def size_table(self) -> ModelSizeTable | None:
        if not self.ok:
            return None
        return ModelSizeTable(
            layer_bytes=self.layer_bytes,
            embedding_bytes=self.embedding_bytes,
            output_bytes=self.output_bytes,
            norm_bytes=self.norm_bytes,
            other_bytes=self.other_bytes,
            moe=self.moe,
            architecture=self.architecture,
            expert_bytes=int(sum(self.layer_expert_bytes)),
            source="gguf",
        )

    def as_dict(self, *, include_tensors: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "ok": self.ok,
            "path": self.path,
            "error": self.error,
            "version": self.version,
            "tensor_count": self.tensor_count,
            "kv_count": self.kv_count,
            "architecture": self.architecture,
            "quant": self.quant,
            "alignment": self.alignment,
            "n_layers": self.n_layers,
            "transformer_blocks": self.transformer_blocks,
            "prediction_blocks": self.prediction_blocks,
            "prediction_layers": list(self.prediction_layers),
            "layer_bytes": list(self.layer_bytes),
            "layer_sizes_mib": [round(value, 6) for value in self.layer_sizes_mib],
            "layer_expert_bytes": list(self.layer_expert_bytes),
            "embedding_bytes": self.embedding_bytes,
            "output_bytes": self.output_bytes,
            "norm_bytes": self.norm_bytes,
            "other_bytes": self.other_bytes,
            "total_bytes": self.total_bytes,
            "weight_mib": round(self.weight_mib, 6),
            "file_size_bytes": self.file_size_bytes,
            "data_offset": self.data_offset,
            "data_truncated": self.data_truncated,
            "moe": self.moe,
            "expert_count": self.expert_count,
            "context_length": self.context_length,
            "block_count": self.block_count,
            "metadata": dict(self.metadata),
            "tensor_count_declared": self.tensor_count,
        }
        if include_tensors:
            data["tensors"] = [tensor.as_dict() for tensor in self.tensors]
        return data


def _check_nonneg_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{label} must be an integer byte count")
        value = int(value)
    value = int(value)
    if value < 0:
        raise ValueError(f"{label} must be non-negative")
    return value


def size_table_from_explicit(
    layer_bytes: Sequence[int | float] | None = None,
    layer_sizes_mib: Sequence[int | float] | None = None,
    *,
    n_layers: int | None = None,
    embedding_bytes: int = 0,
    output_bytes: int = 0,
    norm_bytes: int = 0,
    other_bytes: int = 0,
    moe: bool | None = None,
    architecture: str | None = None,
    expert_bytes: int = 0,
    source: str = "explicit",
) -> ModelSizeTable:
    """Build a ModelSizeTable from explicit test sizes (bytes or MiB)."""
    if layer_bytes is not None and layer_sizes_mib is not None:
        raise ValueError("provide either layer_bytes or layer_sizes_mib, not both")
    if layer_sizes_mib is not None:
        layers: list[int] = []
        for index, value in enumerate(layer_sizes_mib):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"layer_sizes_mib[{index}] must be numeric")
            number = float(value)
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"layer_sizes_mib[{index}] must be finite and >= 0")
            layers.append(int(round(number * MIB)))
    elif layer_bytes is not None:
        layers = [
            _check_nonneg_int(value, f"layer_bytes[{index}]")
            for index, value in enumerate(layer_bytes)
        ]
    else:
        layers = []
    if n_layers is not None:
        count = _check_nonneg_int(n_layers, "n_layers")
        if not layers:
            layers = [0] * count
        elif len(layers) != count:
            raise ValueError(
                f"n_layers={count} does not match len(layer_bytes)={len(layers)}"
            )
    return ModelSizeTable(
        layer_bytes=tuple(layers),
        embedding_bytes=_check_nonneg_int(embedding_bytes, "embedding_bytes"),
        output_bytes=_check_nonneg_int(output_bytes, "output_bytes"),
        norm_bytes=_check_nonneg_int(norm_bytes, "norm_bytes"),
        other_bytes=_check_nonneg_int(other_bytes, "other_bytes"),
        moe=moe,
        architecture=architecture,
        expert_bytes=_check_nonneg_int(expert_bytes, "expert_bytes"),
        source=source,
    )


def size_table_from_layer_mib(
    layer_sizes_mib: Sequence[int | float],
    **kwargs: Any,
) -> ModelSizeTable:
    return size_table_from_explicit(layer_sizes_mib=layer_sizes_mib, **kwargs)


def _is_prediction_tensor_name(name: str) -> bool:
    lowered = name.lower()
    return ".nextn." in lowered or bool(_NEXTN_RE.search(name))


def _classify_tensor_name(name: str) -> tuple[str, int | None, bool]:
    block_match = _BLK_RE.search(name)
    if block_match:
        layer = int(block_match.group(1))
        is_expert = bool(_EXPERT_RE.search(name))
        return "layer", layer, is_expert
    lowered = name.lower()
    if _EMBED_RE.search(name):
        return "embedding", None, False
    if _OUTPUT_RE.search(name):
        return "output", None, False
    if "norm" in lowered:
        return "norm", None, False
    return "other", None, False


def size_table_from_tensor_sizes(
    tensor_sizes: Mapping[str, int | float],
    *,
    units: str = "bytes",
    moe: bool | None = None,
    architecture: str | None = None,
) -> ModelSizeTable:
    """Build a ModelSizeTable from an explicit test tensor name->size table.

    ``units`` may be ``"bytes"`` or ``"mib"``.  Tensor names are classified
    with the same rules as real GGUF tensors.
    """
    unit = str(units or "bytes").strip().lower()
    if unit not in {"bytes", "mib", "mib_float"}:
        raise ValueError("units must be 'bytes' or 'mib'")
    layer_map: dict[int, int] = {}
    embed = output = norm = other = expert = 0
    for raw_name, raw_value in tensor_sizes.items():
        name = str(raw_name)
        value = float(raw_value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"tensor {name!r} size must be finite and >= 0")
        size = int(round(value * MIB)) if unit != "bytes" else _check_nonneg_int(raw_value, f"tensor {name!r}")
        role, layer, is_expert = _classify_tensor_name(name)
        if role == "layer" and layer is not None:
            layer_map[layer] = layer_map.get(layer, 0) + size
            if is_expert:
                expert += size
        elif role == "embedding":
            embed += size
        elif role == "output":
            output += size
        elif role == "norm":
            norm += size
        else:
            other += size
    n_layers = (max(layer_map) + 1) if layer_map else 0
    layers = [layer_map.get(index, 0) for index in range(n_layers)]
    if moe is None and expert > 0:
        moe = True
    return ModelSizeTable(
        layer_bytes=tuple(layers),
        embedding_bytes=embed,
        output_bytes=output,
        norm_bytes=norm,
        other_bytes=other,
        moe=moe,
        architecture=architecture,
        expert_bytes=expert,
        source="explicit_tensor_table",
    )


def tensor_nbytes(dims: Sequence[int], ggml_type: int) -> int:
    """Exact tensor byte size from GGML dimensions and quant type."""
    if not dims:
        raise GGUFInspectError("tensor has no dimensions")
    n_elem = 1
    for dim in dims:
        value = int(dim)
        if value <= 0:
            raise GGUFInspectError(f"invalid tensor dimension {value}")
        n_elem *= value
        if n_elem > _MAX_ELEMENT_PRODUCT:
            raise GGUFInspectError("tensor element count too large")
    sizes = GGML_QUANT_SIZES.get(int(ggml_type))
    if sizes is None:
        raise GGUFInspectError(f"unsupported ggml type: {ggml_type}")
    block_size, type_size = sizes
    if block_size <= 0 or type_size <= 0:
        raise GGUFInspectError(f"invalid quant size for ggml type {ggml_type}")
    if n_elem % block_size != 0:
        raise GGUFInspectError(
            f"tensor element count {n_elem} is not a multiple of "
            f"block size {block_size} for ggml type {ggml_type}"
        )
    return int((n_elem // block_size) * type_size)


class _Reader:
    def __init__(self, stream: BinaryIO, file_size: int) -> None:
        self.stream = stream
        self.file_size = int(file_size)

    def position(self) -> int:
        return int(self.stream.tell())

    def remaining(self) -> int:
        return max(0, self.file_size - self.position())

    def read_exact(self, count: int) -> bytes:
        if count < 0 or count > self.remaining():
            raise GGUFInspectError(
                f"unexpected EOF at offset {self.position()} "
                f"(wanted {count} bytes, {self.remaining()} remaining)"
            )
        data = self.stream.read(count)
        if len(data) != count:
            raise GGUFInspectError(
                f"unexpected EOF at offset {self.position()} "
                f"(wanted {count} bytes, got {len(data)})"
            )
        return data

    def skip(self, count: int) -> None:
        if count < 0 or count > self.remaining():
            raise GGUFInspectError(
                f"unexpected EOF at offset {self.position()} (skipping {count} bytes)"
            )
        self.stream.seek(count, 1)

    def u8(self) -> int:
        return self.read_exact(1)[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.read_exact(2))[0]

    def i16(self) -> int:
        return struct.unpack("<h", self.read_exact(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read_exact(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.read_exact(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read_exact(8))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.read_exact(8))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.read_exact(4))[0]

    def f64(self) -> float:
        return struct.unpack("<d", self.read_exact(8))[0]

    def string(self, *, max_bytes: int = _MAX_STRING_BYTES) -> str:
        length = self.u64()
        if length > max_bytes:
            raise GGUFInspectError(f"string length too large: {length}")
        raw = self.read_exact(int(length))
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GGUFInspectError("invalid UTF-8 string in GGUF metadata") from exc


def _skip_value(reader: _Reader, vtype: int, depth: int = 0) -> None:
    if depth > 8:
        raise GGUFInspectError("GGUF metadata nesting too deep")
    fixed = _FIXED_VALUE_SIZES.get(vtype)
    if fixed is not None:
        reader.skip(fixed)
        return
    if vtype == _GTYPE_STRING:
        length = reader.u64()
        if length > _MAX_STRING_BYTES:
            raise GGUFInspectError(f"string length too large: {length}")
        reader.skip(int(length))
        return
    if vtype == _GTYPE_ARRAY:
        etype = reader.u32()
        count = reader.u64()
        if count > _MAX_ARRAY_ELEMENTS:
            raise GGUFInspectError(f"array length too large: {count}")
        fixed_elem = _FIXED_VALUE_SIZES.get(etype)
        if fixed_elem is not None:
            reader.skip(int(count) * fixed_elem)
            return
        if etype == _GTYPE_STRING:
            # Strings are length-prefixed; each element needs at least 8 bytes.
            if count > reader.remaining() // 8 + 1:
                raise GGUFInspectError("array count exceeds file size")
            for _ in range(int(count)):
                length = reader.u64()
                if length > _MAX_STRING_BYTES:
                    raise GGUFInspectError(f"string length too large: {length}")
                reader.skip(int(length))
            return
        if etype == _GTYPE_ARRAY:
            if count > reader.remaining() // 12 + 1:
                raise GGUFInspectError("array count exceeds file size")
            for _ in range(int(count)):
                _skip_value(reader, _GTYPE_ARRAY, depth + 1)
            return
        raise GGUFInspectError(f"unknown GGUF array element type: {etype}")
    raise GGUFInspectError(f"unknown GGUF value type: {vtype}")


def _read_scalar_value(reader: _Reader, vtype: int) -> Any:
    if vtype == _GTYPE_UINT8:
        return reader.u8()
    if vtype == _GTYPE_INT8:
        return struct.unpack("<b", reader.read_exact(1))[0]
    if vtype == _GTYPE_UINT16:
        return reader.u16()
    if vtype == _GTYPE_INT16:
        return reader.i16()
    if vtype == _GTYPE_UINT32:
        return reader.u32()
    if vtype == _GTYPE_INT32:
        return reader.i32()
    if vtype == _GTYPE_FLOAT32:
        return reader.f32()
    if vtype == _GTYPE_BOOL:
        return bool(reader.u8())
    if vtype == _GTYPE_STRING:
        return reader.string()
    if vtype == _GTYPE_UINT64:
        return reader.u64()
    if vtype == _GTYPE_INT64:
        return reader.i64()
    if vtype == _GTYPE_FLOAT64:
        return reader.f64()
    raise GGUFInspectError(f"value type {vtype} is not scalar")


def _interesting_key(key: str) -> bool:
    if key in {
        "general.architecture",
        "general.file_type",
        "general.alignment",
        "general.name",
    }:
        return True
    return key.endswith(
        (
            ".block_count",
            ".context_length",
            ".expert_count",
            ".expert_used_count",
            ".embedding_length",
            ".feed_forward_length",
        )
    )


def _infer_quant(metadata: Mapping[str, Any], type_counts: Mapping[int, int]) -> str | None:
    file_type = metadata.get("general.file_type")
    if isinstance(file_type, int) and not isinstance(file_type, bool):
        if file_type in FILE_TYPE_NAMES:
            return FILE_TYPE_NAMES[file_type]
    if type_counts:
        ranked = sorted(type_counts.items(), key=lambda item: (-item[1], item[0]))
        for ggml_type, _count in ranked:
            name = GGML_TYPE_NAMES.get(ggml_type)
            if name and name not in {"F32", "F16", "BF16", "I8", "I16", "I32", "I64", "F64"}:
                return name
        return GGML_TYPE_NAMES.get(ranked[0][0])
    return None


def _error_info(path: Path, error: str, *, file_size: int = 0) -> GGUFInfo:
    return GGUFInfo(
        ok=False,
        path=str(path),
        error=error,
        file_size_bytes=file_size,
    )


def inspect_gguf(path: str | Path) -> GGUFInfo:
    """Inspect a GGUF file and return exact size metadata.

    Missing/malformed/unsupported files return ``ok=False`` with an error
    instead of raising.  Metadata-only synthetic fixtures with no payload are
    accepted; a partially present/truncated payload is flagged via
    ``data_truncated`` and rejected by ``inspect_gguf_strict``.
    """
    path = Path(path)
    try:
        file_size = path.stat().st_size
        if not path.is_file():
            return _error_info(path, f"not a file: {path}", file_size=file_size)
        with path.open("rb") as stream:
            return _parse_gguf(stream, path, file_size)
    except (GGUFInspectError, OSError, struct.error, UnicodeError, ValueError, OverflowError) as exc:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        return _error_info(path, str(exc), file_size=size)


def inspect_gguf_strict(path: str | Path) -> GGUFInfo:
    """Like inspect_gguf, but raises GGUFInspectError on malformed files."""
    info = inspect_gguf(path)
    if not info.ok:
        raise GGUFInspectError(info.error or f"failed to inspect GGUF: {path}")
    if info.data_truncated:
        raise GGUFInspectError(
            f"GGUF tensor payload is truncated: {info.path} "
            f"(declared data beyond {info.file_size_bytes} bytes)"
        )
    return info


def _parse_gguf(stream: BinaryIO, path: Path, file_size: int) -> GGUFInfo:
    reader = _Reader(stream, file_size)
    magic = reader.read_exact(4)
    if magic != GGUF_MAGIC:
        raise GGUFInspectError(f"not a GGUF file (magic={magic!r})")
    version = reader.u32()
    if version not in SUPPORTED_VERSIONS:
        raise GGUFInspectError(f"unsupported GGUF version: {version}")
    tensor_count = reader.u64()
    kv_count = reader.u64()
    if tensor_count > _MAX_TENSOR_COUNT:
        raise GGUFInspectError(f"tensor count unreasonably large: {tensor_count}")
    if kv_count > _MAX_KV_COUNT:
        raise GGUFInspectError(f"metadata KV count unreasonably large: {kv_count}")
    if tensor_count > (file_size // 16) + 1:
        raise GGUFInspectError("tensor count exceeds file size")
    if kv_count > (file_size // 8) + 1:
        raise GGUFInspectError("KV count exceeds file size")

    metadata: dict[str, Any] = {}
    for _ in range(int(kv_count)):
        key = reader.string()
        vtype = reader.u32()
        if vtype == _GTYPE_ARRAY:
            _skip_value(reader, vtype)
            continue
        if _interesting_key(key):
            metadata[key] = _read_scalar_value(reader, vtype)
        else:
            _skip_value(reader, vtype)

    tensors: list[TensorInfo] = []
    type_counts: dict[int, int] = {}
    layer_bytes_map: dict[int, int] = {}
    layer_expert_map: dict[int, int] = {}
    prediction_layer_set: set[int] = set()
    embed_bytes = output_bytes = norm_bytes = other_bytes = 0
    max_data_end = 0

    for _ in range(int(tensor_count)):
        name = reader.string()
        n_dims = reader.u32()
        if n_dims <= 0 or n_dims > _MAX_DIMS:
            raise GGUFInspectError(f"tensor {name!r}: invalid dimension count {n_dims}")
        dims = tuple(reader.u64() for _ in range(int(n_dims)))
        ggml_type = reader.u32()
        offset = reader.u64()
        if offset > _MAX_ELEMENT_PRODUCT:
            raise GGUFInspectError(f"tensor {name!r}: offset too large")
        type_name = GGML_TYPE_NAMES.get(ggml_type)
        if type_name is None:
            raise GGUFInspectError(f"tensor {name!r}: unsupported ggml type {ggml_type}")
        nbytes = tensor_nbytes(dims, ggml_type)
        role, layer, is_expert = _classify_tensor_name(name)
        tensor = TensorInfo(
            name=name,
            dims=dims,
            ggml_type=ggml_type,
            type_name=type_name,
            offset=int(offset),
            nbytes=nbytes,
            role=role,
            layer=layer,
            is_expert=is_expert,
        )
        tensors.append(tensor)
        type_counts[ggml_type] = type_counts.get(ggml_type, 0) + 1
        max_data_end = max(max_data_end, int(offset) + nbytes)
        if role == "layer" and layer is not None:
            layer_bytes_map[layer] = layer_bytes_map.get(layer, 0) + nbytes
            if is_expert:
                layer_expert_map[layer] = layer_expert_map.get(layer, 0) + nbytes
            if _is_prediction_tensor_name(name):
                prediction_layer_set.add(layer)
        elif role == "embedding":
            embed_bytes += nbytes
        elif role == "output":
            output_bytes += nbytes
        elif role == "norm":
            norm_bytes += nbytes
        else:
            other_bytes += nbytes

    architecture = metadata.get("general.architecture")
    if not isinstance(architecture, str):
        architecture = None
    alignment_raw = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    alignment = DEFAULT_ALIGNMENT
    if isinstance(alignment_raw, int) and not isinstance(alignment_raw, bool):
        if alignment_raw <= 0 or alignment_raw > (1 << 20):
            raise GGUFInspectError(f"invalid general.alignment: {alignment_raw}")
        alignment = int(alignment_raw)

    data_offset = (reader.position() + alignment - 1) // alignment * alignment
    data_truncated = bool(
        file_size > data_offset and max_data_end > 0 and data_offset + max_data_end > file_size
    )

    block_count: int | None = None
    expert_count: int | None = None
    context_length: int | None = None
    if architecture:
        value = metadata.get(f"{architecture}.block_count")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            block_count = int(value)
        value = metadata.get(f"{architecture}.expert_count")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            expert_count = int(value)
        value = metadata.get(f"{architecture}.context_length")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            context_length = int(value)

    inferred_layers = (max(layer_bytes_map) + 1) if layer_bytes_map else 0
    n_layers = max(block_count or 0, inferred_layers)
    layer_bytes = tuple(layer_bytes_map.get(index, 0) for index in range(n_layers))
    layer_expert_bytes = tuple(layer_expert_map.get(index, 0) for index in range(n_layers))
    prediction_layers = tuple(
        sorted(layer for layer in prediction_layer_set if 0 <= layer < n_layers)
    )
    prediction_blocks = len(prediction_layers)
    transformer_blocks = max(0, n_layers - prediction_blocks)
    total_bytes = (
        sum(layer_bytes)
        + embed_bytes
        + output_bytes
        + norm_bytes
        + other_bytes
    )
    if total_bytes <= 0 and tensor_count > 0:
        raise GGUFInspectError("GGUF declares tensors but zero tensor bytes")
    moe: bool | None = None
    if expert_count is not None:
        moe = expert_count > 1
    elif any(tensor.is_expert for tensor in tensors):
        moe = True
    elif architecture:
        moe = "moe" in architecture.lower()

    return GGUFInfo(
        ok=True,
        path=str(path),
        error=None,
        version=version,
        tensor_count=int(tensor_count),
        kv_count=int(kv_count),
        architecture=architecture,
        quant=_infer_quant(metadata, type_counts),
        alignment=alignment,
        n_layers=n_layers,
        transformer_blocks=transformer_blocks,
        prediction_blocks=prediction_blocks,
        prediction_layers=prediction_layers,
        layer_bytes=layer_bytes,
        layer_expert_bytes=layer_expert_bytes,
        embedding_bytes=embed_bytes,
        output_bytes=output_bytes,
        norm_bytes=norm_bytes,
        other_bytes=other_bytes,
        total_bytes=total_bytes,
        file_size_bytes=file_size,
        data_offset=data_offset,
        data_truncated=data_truncated,
        moe=moe,
        expert_count=expert_count,
        context_length=context_length,
        block_count=block_count,
        metadata=metadata,
        tensors=tuple(tensors),
    )


# Friendly aliases for callers/tests.
inspect_gguf_file = inspect_gguf
parse_gguf = inspect_gguf
tensor_size_bytes = tensor_nbytes
size_table_from_layers = size_table_from_explicit
size_table_from_tensor_table = size_table_from_tensor_sizes
