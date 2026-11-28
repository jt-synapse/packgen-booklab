"""Zero-dependency runtime inspection helpers for bytecode, memory, and Unicode."""

import dis
import sys
import unicodedata
from typing import Any

_DEFAULT_PANELS: dict[str, Any] = {
    "bytecode": None,
    "memory": None,
    "unicode": None,
}
_PANELS: dict[str, Any] = dict(_DEFAULT_PANELS)


def _is_mutable(value: Any) -> bool:
    """Return True for known mutable containers or non-hashable objects."""
    if isinstance(value, (list, dict, set, bytearray, memoryview)):
        return True
    try:
        hash(value)
    except TypeError:
        return True
    return False


def bytecode(target: Any) -> dict[str, Any]:
    """Disassemble target dynamically for the active Python interpreter."""
    code_or_obj = compile(target, "<inspect>", "exec") if isinstance(target, str) else target
    instructions = [
        {
            "offset": instr.offset,
            "opname": instr.opname,
            "arg": instr.arg,
            "argrepr": instr.argrepr,
            "starts_line": instr.starts_line,
            "is_jump_target": instr.is_jump_target,
        }
        for instr in dis.get_instructions(code_or_obj)
    ]
    return {
        "python_version": sys.version.split()[0],
        "instructions": instructions,
    }


def memory(items: dict[str, Any]) -> list[dict[str, Any]]:
    """Inspect object identity, size, mutability, and aliasing across named items."""
    id_groups: dict[int, list[str]] = {}
    for name, value in items.items():
        id_groups.setdefault(id(value), []).append(name)

    entries: list[dict[str, Any]] = []
    for name, value in items.items():
        obj_id = id(value)
        entries.append(
            {
                "name": name,
                "type": type(value).__name__,
                "id_hex": hex(obj_id),
                "size_bytes": sys.getsizeof(value),
                "mutable": _is_mutable(value),
                "repr": repr(value),
                "shared_with": [other for other in id_groups[obj_id] if other != name],
            }
        )
    return entries


def unicode(
    text: str,
    encodings: tuple[str, ...] = ("utf-8", "cp1252", "utf-16le"),
) -> dict[str, Any]:
    """Inspect Unicode code points and byte encodings for text."""
    code_points = [
        {
            "char": ch,
            "code_point": f"U+{ord(ch):04X}",
            "name": unicodedata.name(ch, "<unnamed>"),
            "category": unicodedata.category(ch),
            "combining": unicodedata.combining(ch),
        }
        for ch in text
    ]

    encodings_out: dict[str, dict[str, Any]] = {}
    for enc in encodings:
        try:
            encoded = text.encode(enc)
        except (UnicodeEncodeError, LookupError) as exc:
            encodings_out[enc] = {
                "hex": None,
                "byte_count": 0,
                "error": str(exc),
            }
        else:
            encodings_out[enc] = {
                "hex": encoded.hex(),
                "byte_count": len(encoded),
                "error": None,
            }

    return {
        "text": text,
        "code_points": code_points,
        "encodings": encodings_out,
    }


def emit(panel_name: str, payload: Any) -> None:
    """Register structured inspector output for a named panel."""
    _PANELS[panel_name] = payload


def collect_panels() -> dict[str, Any]:
    """Return a copy of all emitted inspector panels."""
    return dict(_PANELS)


def reset_panels() -> None:
    """Reset all inspector panels to their default empty state."""
    _PANELS.clear()
    _PANELS.update(_DEFAULT_PANELS)
