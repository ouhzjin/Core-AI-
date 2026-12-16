"""Explicit source symbol mapping. Not a diagnostic or EC57 class mapping."""

_SYMBOLS = {
    "N": ("N", "L", "R", "B", "e", "j", "n"),
    "S": ("A", "a", "J", "S"),
    "V": ("V", "r", "E"),
    "F": ("F",),
    "P": ("/", "f"),
    "U": ("Q",),
}
MITDB_MAP = {symbol: label for label, symbols in _SYMBOLS.items() for symbol in symbols}
BEAT_CLASSES = ("N", "S", "V", "F", "P", "U")


def map_mitdb_symbol(symbol: str) -> str | None:
    """Return None for non-beat/unsupported annotations, not a negative sample."""
    return MITDB_MAP.get(symbol)


def mitdb_patient_group(record_id: str) -> str:
    """201 and 202 are from the same subject per the PhysioNet v1.0.0 dataset."""
    return "mitdb:201-202" if record_id in {"201", "202"} else f"mitdb:{record_id}"
