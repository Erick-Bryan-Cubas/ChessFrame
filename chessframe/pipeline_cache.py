from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def file_identity(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


class PipelineCache:
    def __init__(self, video: Path, root: Path | None, *, legacy_root: Path | None = None) -> None:
        key = self._key(file_identity(video))
        self.root = root / key if root is not None else None
        self.legacy_root = legacy_root / key if root is not None and legacy_root is not None else None

    @staticmethod
    def _key(values: object) -> str:
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:24]

    def path(self, stage: str, settings: object) -> Path | None:
        if self.root is None:
            return None
        return self.root / f"{stage}-{self._key(settings)}.json"

    def load(self, path: Path | None):
        data = self.read(path)
        if data is None and path is not None and self.legacy_root is not None:
            return self.read(self.legacy_root / path.name)
        return data

    @staticmethod
    def read(path: Path | None):
        if path is not None:
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        return None

    @staticmethod
    def write(path: Path | None, data: object) -> None:
        if path is not None:
            PipelineCache.write_text(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")))

    @staticmethod
    def write_text(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as file:
            temporary_path = Path(file.name)
            try:
                file.write(content)
                file.close()
                os.replace(temporary_path, path)
            finally:
                file.close()
                temporary_path.unlink(missing_ok=True)
