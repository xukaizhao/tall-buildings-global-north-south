"""Resolve input tables with either their current or a legacy filename."""
from pathlib import Path


def input_csv(directory: Path, filename: str, legacy_pattern: str) -> Path:
    path = directory / filename
    if path.is_file():
        return path
    matches = list(directory.glob(legacy_pattern))
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(f"Multiple inputs match {legacy_pattern}. Use {filename}.")
    raise FileNotFoundError(path)
