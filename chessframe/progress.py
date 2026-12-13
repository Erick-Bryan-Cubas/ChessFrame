from __future__ import annotations

import sys

from alive_progress import alive_bar


def progress_bar(total: int | None, title: str, *, enabled: bool = True):
    """Use characters supported by the terminal or redirected output."""
    options = {}
    try:
        "█⚠".encode(sys.stdout.encoding or "utf-8")
    except UnicodeEncodeError:
        options["theme"] = "classic"
    return alive_bar(total, title=title, enrich_print=False, disable=not enabled, **options)
