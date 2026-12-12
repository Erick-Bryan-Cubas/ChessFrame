from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class ResolvedVideo:
    video_path: Path
    title: str
    subtitle_path: Path | None = None


def is_url(source: str) -> bool:
    return source.strip().lower().startswith(("http://", "https://"))


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip()
    return cleaned[:100] or "chess_video"


def find_local_subtitle(video_path: Path, language: str | None = None) -> Path | None:
    """Procura legendas .vtt/.srt ao lado do arquivo de vídeo local."""
    parent = video_path.parent
    stem = video_path.stem

    preferred_langs: list[str] = []
    if language:
        preferred_langs.append(language.lower())
    else:
        preferred_langs.extend(["pt-br", "pt", "en"])

    candidates: list[Path] = []
    for ext in (".vtt", ".srt"):
        direct = parent / f"{stem}{ext}"
        if direct.exists():
            candidates.append(direct)
        for lang in preferred_langs:
            lang_file = parent / f"{stem}.{lang}{ext}"
            if lang_file.exists():
                candidates.append(lang_file)

    if candidates:
        return candidates[0]

    # Fallback para qualquer arquivo stem.*.vtt ou stem.*.srt
    for ext in ("vtt", "srt"):
        matches = sorted(parent.glob(f"{stem}.*.{ext}"))
        if matches:
            return matches[0]

    return None


def resolve_video_source(
    source: str,
    cache_dir: Path = Path(".cache/videos"),
    download_subtitles: bool = True,
    language: str | None = None,
) -> ResolvedVideo:
    """
    Resolve uma entrada (arquivo local ou URL do YouTube) para vídeo local,
    título e legenda opcional (.vtt/.srt) se disponível.
    """
    if not is_url(source):
        video_path = Path(source)
        if not video_path.exists():
            raise FileNotFoundError(f"Arquivo de vídeo não encontrado: {video_path}")
        sub_path = find_local_subtitle(video_path, language=language)
        return ResolvedVideo(
            video_path=video_path,
            title=video_path.stem,
            subtitle_path=sub_path,
        )

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "Para usar links do YouTube diretamente, instale o yt-dlp: pip install yt-dlp"
        ) from exc

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"Baixando vídeo da URL: {source}")

    sub_langs = [language] if language else ["pt", "pt-BR", "en"]
    ydl_opts: dict = {
        "format": "bestvideo[height<=720][ext=mp4]+bestaudio/best[height<=720][ext=mp4]/best",
        "outtmpl": str(cache_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": False,
        "no_warnings": True,
    }
    if download_subtitles:
        ydl_opts.update(
            {
                "writesubtitles": True,
                "writeautomaticsub": True,
                "subtitleslangs": sub_langs,
                "subtitlesformat": "vtt/srt/best",
            }
        )

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(source, download=True)
        filename = Path(ydl.prepare_filename(info))
        video_id = str(info.get("id") or filename.stem)
        title = sanitize_filename(str(info.get("title") or filename.stem))

    if not filename.exists():
        candidates = [
            p
            for p in sorted(cache_dir.glob(f"{video_id}.*"))
            if p.suffix.lower() not in (".vtt", ".srt", ".json", ".part")
        ]
        if not candidates:
            raise RuntimeError("Não foi possível localizar o arquivo baixado pelo yt-dlp.")
        filename = candidates[0]

    sub_path = find_local_subtitle(filename, language=language)
    print(f"Vídeo pronto em: {filename}")
    if sub_path is not None:
        print(f"Legenda detectada automaticamente: {sub_path.name}")

    return ResolvedVideo(
        video_path=filename,
        title=title,
        subtitle_path=sub_path,
    )
