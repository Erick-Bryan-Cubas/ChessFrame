"""Video2PGN: CLI automática para extração de PGN com comentários de vídeos de xadrez 2D."""

from .move_tracker import DetectedEvent, GameRecord, MoveTracker
from .pgn_exporter import (
    align_transcript_to_games,
    append_pgn_comment,
    export_games_pgn,
    format_timestamp,
    sanitize_pgn_text,
)
from .transcriber import TranscriptSegment, parse_subtitle_file

__all__ = [
    "DetectedEvent",
    "GameRecord",
    "MoveTracker",
    "TranscriptSegment",
    "align_transcript_to_games",
    "append_pgn_comment",
    "export_games_pgn",
    "format_timestamp",
    "parse_subtitle_file",
    "sanitize_pgn_text",
]

__version__ = "0.4.1"
