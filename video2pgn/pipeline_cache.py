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
    def __init__(self, video: Path, root: Path | None) -> None:
        self.root = root / self._key(file_identity(video)) if root is not None else None

    @staticmethod
    def _key(values: object) -> str:
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:24]

    def path(self, stage: str, settings: object) -> Path | None:
        if self.root is None:
            return None
        return self.root / f"{stage}-{self._key(settings)}.json"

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
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as file:
            temporary_path = Path(file.name)
            try:
                json.dump(data, file, ensure_ascii=False, separators=(",", ":"))
                file.close()
                os.replace(temporary_path, path)
            finally:
                file.close()
                temporary_path.unlink(missing_ok=True)
