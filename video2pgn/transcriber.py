from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import numpy as np


DEFAULT_LANGUAGE = "pt"
DEFAULT_WHISPER_DEVICE = "cuda"
DEFAULT_WHISPER_COMPUTE = "float16"

_CUDA_DLL_DIRECTORY_HANDLES: dict[Path, object] = {}


def _register_windows_cuda_dll_directories() -> None:
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    nvidia_roots = {Path(path) / "nvidia" for path in sys.path if path}
    directories = {
        root / package / "bin"
        for root in nvidia_roots
        for package in ("cublas", "cudnn")
    }

    for name, value in os.environ.items():
        if name.startswith("CUDA_PATH_V12_") or (
            name == "CUDA_PATH" and Path(value).name.lower().startswith("v12.")
        ):
            directories.add(Path(value) / "bin")

    cuda_root = (
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "NVIDIA GPU Computing Toolkit"
        / "CUDA"
    )
    directories.update(path / "bin" for path in cuda_root.glob("v12.*"))

    for directory in sorted(directories):
        if directory.is_dir() and directory not in _CUDA_DLL_DIRECTORY_HANDLES:
            _CUDA_DLL_DIRECTORY_HANDLES[directory] = os.add_dll_directory(str(directory))


@dataclass(frozen=True)
class TranscriptSegment:
    """Trecho de fala com início e fim em segundos."""

    start: float
    end: float
    text: str

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) * 0.5


_TIME_RE = re.compile(
    r"(?:(?P<h>\d+):)?(?P<m>\d{1,2}):(?P<s>\d{2})[.,](?P<ms>\d{1,3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


def _parse_timestamp_sec(raw: str) -> float | None:
    match = _TIME_RE.search(raw.strip())
    if not match:
        return None
    hours = int(match.group("h") or 0)
    minutes = int(match.group("m"))
    seconds = int(match.group("s"))
    ms_str = match.group("ms").ljust(3, "0")[:3]
    millis = int(ms_str)
    return hours * 3600.0 + minutes * 60.0 + seconds + millis / 1000.0


def _clean_caption_text(lines: list[str]) -> str:
    joined = " ".join(line.strip() for line in lines if line.strip())
    no_tags = _TAG_RE.sub("", joined)
    no_entities = (
        no_tags.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    return re.sub(r"\s+", " ", no_entities).strip()


def _deduplicate_rolling_segments(
    segments: list[TranscriptSegment],
) -> list[TranscriptSegment]:
    """
    Remove duplicações comuns em legendas automáticas rolantes do YouTube
    (onde a linha anterior é repetida no bloco seguinte).
    """
    cleaned: list[TranscriptSegment] = []
    prev_text = ""

    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue

        if prev_text:
            low_prev = prev_text.lower()
            low_curr = text.lower()
            if low_curr == low_prev:
                continue
            if low_curr.startswith(low_prev):
                text = text[len(prev_text) :].strip()
            else:
                prev_words = prev_text.split()
                curr_words = text.split()
                max_ov = min(len(prev_words), len(curr_words), 12)
                overlap = 0
                for k in range(max_ov, 0, -1):
                    if [w.lower() for w in prev_words[-k:]] == [
                        w.lower() for w in curr_words[:k]
                    ]:
                        overlap = k
                        break
                if overlap > 0:
                    text = " ".join(curr_words[overlap:]).strip()

        if text:
            cleaned.append(TranscriptSegment(start=seg.start, end=seg.end, text=text))
            prev_text = seg.text.strip()

    return cleaned


def parse_subtitle_file(
    subtitle_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> list[TranscriptSegment]:
    """Lê legendas .vtt (WebVTT) ou .srt e retorna segmentos de fala limpos."""
    raw_content = subtitle_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\r?\n\s*\r?\n", raw_content)

    raw_segments: list[TranscriptSegment] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue

        time_line_idx = next(
            (i for i, ln in enumerate(lines) if "-->" in ln),
            None,
        )
        if time_line_idx is None:
            continue

        parts = lines[time_line_idx].split("-->")
        if len(parts) < 2:
            continue

        start = _parse_timestamp_sec(parts[0])
        end = _parse_timestamp_sec(parts[1])
        if start is None or end is None:
            continue
        if end < start_sec:
            continue
        if end_sec is not None and start > end_sec:
            continue

        text = _clean_caption_text(lines[time_line_idx + 1 :])
        if text:
            raw_segments.append(TranscriptSegment(start=start, end=end, text=text))

    return _deduplicate_rolling_segments(raw_segments)


def _decode_audio_with_pyav(
    video_path: Path,
    sample_rate: int = 16000,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> np.ndarray:
    """
    Decodifica áudio para mono 16kHz float32 diretamente via PyAV (`av.open`),
    sem passar o argumento incompatível `metadata_errors`.
    """
    import av

    resampler_cls = getattr(av, "AudioResampler", None) or av.audio.resampler.AudioResampler
    resampler = resampler_cls(
        format="s16",
        layout="mono",
        rate=sample_rate,
    )

    chunks: list[np.ndarray] = []
    with av.open(str(video_path), mode="r") as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise RuntimeError("O arquivo de vídeo não possui faixa de áudio.")
        stream = audio_streams[0]

        for frame in container.decode(stream):
            if (
                end_sec is not None
                and getattr(frame, "pts", None) is not None
                and getattr(frame, "time_base", None) is not None
            ):
                frame_time = float(frame.pts * frame.time_base)
                if frame_time > end_sec + 2.0:
                    break

            resampled = resampler.resample(frame)
            if resampled is None:
                continue
            if not isinstance(resampled, list):
                resampled = [resampled]
            for rframe in resampled:
                if rframe is not None:
                    chunks.append(rframe.to_ndarray().reshape(-1))

        # Flush final do resampler
        flushed = resampler.resample(None)
        if flushed is not None:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rframe in flushed:
                if rframe is not None:
                    chunks.append(rframe.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)

    raw_audio = np.concatenate(chunks)
    if raw_audio.dtype.kind in ("i", "u"):
        waveform = raw_audio.astype(np.float32) / 32768.0
    else:
        waveform = raw_audio.astype(np.float32)

    s_idx = max(0, int(round(start_sec * sample_rate)))
    e_idx = (
        min(len(waveform), int(round(end_sec * sample_rate)))
        if end_sec is not None
        else len(waveform)
    )
    if s_idx >= e_idx:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(waveform[s_idx:e_idx], dtype=np.float32)


def _decode_audio_with_ffmpeg(
    video_path: Path,
    sample_rate: int = 16000,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> np.ndarray:
    """Fallback de decodificação de áudio via executável `ffmpeg` no PATH."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Executável 'ffmpeg' não encontrado no PATH.")

    cmd = [ffmpeg_bin, "-nostdin", "-v", "error"]
    if start_sec > 0.0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(video_path)])
    if end_sec is not None and end_sec > start_sec:
        cmd.extend(["-t", f"{end_sec - start_sec:.3f}"])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "pipe:1",
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"ffmpeg falhou ao extrair áudio: {err_msg}")

    if not proc.stdout:
        return np.zeros(0, dtype=np.float32)

    samples_i16 = np.frombuffer(proc.stdout, dtype=np.int16)
    return np.ascontiguousarray(samples_i16.astype(np.float32) / 32768.0, dtype=np.float32)


def decode_audio_16k(
    video_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    sample_rate: int = 16000,
) -> np.ndarray:
    """
    Decodifica a faixa de áudio do vídeo em array 1D float32 a 16kHz.
    Usa PyAV direto (compatível com versões recentes do PyAV) e faz fallback para ffmpeg.
    """
    errors: list[str] = []

    try:
        return _decode_audio_with_pyav(
            video_path=video_path,
            sample_rate=sample_rate,
            start_sec=start_sec,
            end_sec=end_sec,
        )
    except Exception as exc:
        errors.append(f"PyAV: {exc}")

    try:
        return _decode_audio_with_ffmpeg(
            video_path=video_path,
            sample_rate=sample_rate,
            start_sec=start_sec,
            end_sec=end_sec,
        )
    except Exception as exc:
        errors.append(f"ffmpeg: {exc}")

    raise RuntimeError("Não foi possível decodificar o áudio (" + " | ".join(errors) + ").")


def transcribe_video_audio(
    video_path: Path,
    model_size: str = "base",
    language: str | None = DEFAULT_LANGUAGE,
    device: str = DEFAULT_WHISPER_DEVICE,
    compute_type: str = DEFAULT_WHISPER_COMPUTE,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> list[TranscriptSegment]:
    """
    Transcreve o áudio do vídeo localmente usando faster-whisper.
    Decodifica o áudio diretamente em numpy float32 (16kHz) para evitar erros
    de compatibilidade entre faster-whisper e versões recentes do PyAV.
    """
    if device != "cuda":
        raise ValueError("A transcrição aceita exclusivamente device='cuda'; CPU e auto estão desativados.")

    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Dependência 'faster-whisper' não encontrada para extrair comentários. "
            "Rode 'pip install faster-whisper' ou use --no-comments."
        ) from exc

    lang_label = language or "auto"
    print(
        f"Extraindo comentários do áudio com faster-whisper "
        f"(modelo: {model_size} | idioma: {lang_label} | device: {device})..."
    )

    _register_windows_cuda_dll_directories()

    waveform = decode_audio_16k(
        video_path=video_path,
        start_sec=start_sec,
        end_sec=end_sec,
        sample_rate=16000,
    )
    if waveform.size == 0:
        print("  Nenhum áudio encontrado no trecho selecionado.")
        return []

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    segments_iter, info = model.transcribe(
        waveform,
        language=language,
        vad_filter=True,
        beam_size=1,
    )

    detected_lang = getattr(info, "language", None)
    detected_prob = getattr(info, "language_probability", None)
    if detected_lang:
        prob_str = f" ({detected_prob * 100:.0f}%)" if detected_prob is not None else ""
        print(f"  Idioma detectado no áudio: {detected_lang}{prob_str}")

    results: list[TranscriptSegment] = []
    last_log = time.monotonic()

    for seg in segments_iter:
        text = re.sub(r"\s+", " ", seg.text).strip()
        if not text:
            continue
        abs_start = float(seg.start) + start_sec
        abs_end = float(seg.end) + start_sec
        results.append(TranscriptSegment(start=abs_start, end=abs_end, text=text))

        now = time.monotonic()
        if now - last_log >= 5.0:
            mins = int(abs_end) // 60
            secs = int(abs_end) % 60
            print(
                f"  Transcrição em andamento: [{mins:02d}:{secs:02d}] "
                f"({len(results)} trechos extraídos)"
            )
            last_log = now

    print(f"Transcrição concluída: {len(results)} trechos de fala extraídos.")
    return results


def extract_transcript(
    video_path: Path,
    subtitle_path: Path | None = None,
    whisper_model: str = "base",
    language: str | None = DEFAULT_LANGUAGE,
    device: str = DEFAULT_WHISPER_DEVICE,
    compute_type: str = DEFAULT_WHISPER_COMPUTE,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> list[TranscriptSegment]:
    """Obtém a transcrição via legenda (.vtt/.srt) se disponível, ou via faster-whisper."""
    if device != "cuda":
        raise ValueError("A transcrição aceita exclusivamente device='cuda'; CPU e auto estão desativados.")

    if subtitle_path is not None and subtitle_path.exists():
        print(f"Extraindo comentários da legenda: {subtitle_path.name}")
        segments = parse_subtitle_file(
            subtitle_path,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        print(f"Legenda carregada: {len(segments)} trechos de fala.")
        if segments:
            return segments

    return transcribe_video_audio(
        video_path=video_path,
        model_size=whisper_model,
        language=language,
        device=device,
        compute_type=compute_type,
        start_sec=start_sec,
        end_sec=end_sec,
    )
