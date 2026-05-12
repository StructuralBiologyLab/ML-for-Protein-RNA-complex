from __future__ import annotations

from typing import Any

STRUCTURE_KEYS = (
    "structure",
    "pdb",
    "cif",
    "mmcif",
    "structure_content",
    "content",
)

# Keys known NOT to contain structure payload even though they may hold long strings.
SKIP_KEYS = {"msa", "alignment", "sequence", "input_id", "request_id", "id"}


def _looks_like_structure(text: str) -> bool:
    t = text.lstrip()
    if not t:
        return False
    # PDB markers
    if t.startswith(("HEADER", "ATOM", "HETATM", "MODEL", "TITLE", "REMARK")):
        return True
    if "\nATOM " in text or "\nHETATM" in text:
        return True
    # mmCIF markers
    if t.startswith("data_") or "_atom_site." in text or "loop_" in text:
        return True
    return False


def detect_format(text: str) -> str:
    t = text.lstrip()
    if t.startswith("data_") or "_atom_site." in text:
        return "cif"
    return "pdb"


def _walk_for_structure(node: Any) -> str | None:
    """Depth-first walk looking for a structure string, preferring STRUCTURE_KEYS."""
    if isinstance(node, dict):
        # Prefer well-known keys at this level first.
        for key in STRUCTURE_KEYS:
            value = node.get(key)
            if isinstance(value, str) and _looks_like_structure(value):
                return value
        # Then walk children.
        for key, value in node.items():
            if key in SKIP_KEYS:
                continue
            found = _walk_for_structure(value)
            if found:
                return found
        return None

    if isinstance(node, list):
        for item in node:
            found = _walk_for_structure(item)
            if found:
                return found
        return None

    if isinstance(node, str) and _looks_like_structure(node):
        return node

    return None


def extract_structure_text(payload: dict) -> str:
    if not isinstance(payload, dict):
        raise ValueError("Structure response must be a JSON object")

    found = _walk_for_structure(payload)
    if found:
        return found

    raise ValueError("Unable to locate structure content in NVIDIA response")
