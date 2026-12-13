from __future__ import annotations

from dataclasses import dataclass
import os
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
import numpy as np
from alive_progress import alive_bar


DEFAULT_LANGUAGE: str | None = None
DEFAULT_ASR_BACKEND = "whisper"
DEFAULT_ASR_MODEL = "Qwen/Qwen3-ASR-0.6B"
DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_ASR_DEVICE = "cuda"
DEFAULT_ASR_DTYPE = "float16"
DEFAULT_FORCED_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_SPEECH_CONTEXT = "A chess lesson with commentary on games."


def _speech_context(language: str | None) -> str:
    if language and language.casefold().replace("_", "-").split("-")[0] == "pt":
        return "Uma aula de xadrez com comentários sobre partidas."
    return DEFAULT_SPEECH_CONTEXT

_CUDA_DLL_DIRECTORY_HANDLES: dict[Path, object] = {}


def _prepare_huggingface_cache(repo_id: str) -> None:
    """Faz a detecção de symlinks antes dos downloads paralelos no Windows."""
    if sys.platform != "win32" or Path(repo_id).exists():
        return
    from huggingface_hub import constants
    from huggingface_hub.file_download import are_symlinks_supported

    storage = Path(constants.HF_HUB_CACHE) / ("models--" + repo_id.replace("/", "--"))
    are_symlinks_supported(storage)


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


class TranscriptionInterrupted(KeyboardInterrupt):
    """Interrupção que preserva os trechos já transcritos."""

    def __init__(self, segments: list[TranscriptSegment]) -> None:
        super().__init__()
        self.segments = list(segments)


def save_transcript_srt(segments: list[TranscriptSegment], path: Path) -> Path:
    """Salva a transcrição completa, inclusive trechos sem lance associado."""
    def timestamp(seconds: float) -> str:
        ms = max(0, round(seconds * 1000))
        hours, ms = divmod(ms, 3_600_000)
        minutes, ms = divmod(ms, 60_000)
        seconds, ms = divmod(ms, 1000)
        return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"

    entries = []
    for index, segment in enumerate(segments, 1):
        end = max(segment.end, segment.start + 0.001)
        entries.append(
            f"{index}\n{timestamp(segment.start)} --> {timestamp(end)}\n{segment.text}\n"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(entries), encoding="utf-8")
    return path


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

    # SRT can be a word-timed transcript generated by this CLI. Repeated
    # consecutive words in it are separate utterances, not rolling captions.
    if subtitle_path.suffix.lower() == ".vtt":
        return _deduplicate_rolling_segments(raw_segments)
    return raw_segments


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
    model_name: str = DEFAULT_ASR_MODEL,
    language: str | None = DEFAULT_LANGUAGE,
    device: str = DEFAULT_ASR_DEVICE,
    dtype: str = DEFAULT_ASR_DTYPE,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    video_title: str | None = None,
) -> list[TranscriptSegment]:
    """
    Transcreve o áudio localmente com Qwen3-ASR e alinha os trechos no áudio.
    """
    if device != "cuda":
        raise ValueError("A transcrição aceita exclusivamente device='cuda'.")
    if dtype != "float16":
        raise ValueError("Qwen3-ASR usa dtype='float16' para inferência CUDA.")

    _register_windows_cuda_dll_directories()

    try:
        from qwen_asr import Qwen3ASRModel
        from qwen_asr.inference.utils import (
            MAX_FORCE_ALIGN_INPUT_SECONDS,
            SAMPLE_RATE,
            split_audio_into_chunks,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Dependência 'qwen-asr' não encontrada para extrair comentários. "
            "Instale as dependências do projeto ou use --no-comments."
        ) from exc
    import torch

    _prepare_huggingface_cache(model_name)
    _prepare_huggingface_cache(DEFAULT_FORCED_ALIGNER_MODEL)

    waveform = decode_audio_16k(
        video_path=video_path,
        start_sec=start_sec,
        end_sec=end_sec,
        sample_rate=16000,
    )
    if waveform.size == 0:
        return []

    language_name = language
    if language is not None:
        normalized_language = language.strip().casefold().replace("_", "-")
        if normalized_language == "pt" or normalized_language.startswith("pt-"):
            language_name = "Portuguese"
        elif normalized_language == "en" or normalized_language.startswith("en-"):
            language_name = "English"

    audio_chunks = split_audio_into_chunks(
        waveform,
        sr=SAMPLE_RATE,
        max_chunk_sec=MAX_FORCE_ALIGN_INPUT_SECONDS,
    )
    segments: list[TranscriptSegment] = []
    transformers_logger = logging.getLogger("transformers")
    previous_transformers_level = transformers_logger.level
    transformers_logger.setLevel(logging.ERROR)
    try:
        with alive_bar(
            len(audio_chunks),
            title="Transcrevendo comentários",
            enrich_print=False,
        ) as asr_progress:
            model = Qwen3ASRModel.from_pretrained(
                model_name,
                dtype=torch.float16,
                device_map="cuda:0",
                max_inference_batch_size=1,
                max_new_tokens=2048,
                forced_aligner=DEFAULT_FORCED_ALIGNER_MODEL,
                forced_aligner_kwargs={
                    "dtype": torch.float16,
                    "device_map": "cuda:0",
                },
            )

            for audio_chunk, offset_sec in audio_chunks:
                transcriptions = model.transcribe(
                    audio=(audio_chunk, SAMPLE_RATE),
                    language=language_name,
                    context=_speech_context(language),
                    return_time_stamps=True,
                )
                if transcriptions:
                    result = transcriptions[0]
                    transcript_text = getattr(result, "text", "").strip()
                    alignment = getattr(result, "time_stamps", None)
                    aligned_items = getattr(alignment, "items", None)
                    if transcript_text and not aligned_items:
                        raise RuntimeError(
                            "Qwen3-ASR não retornou timestamps. "
                            "Verifique se o ForcedAligner está disponível."
                        )

                    for item in aligned_items or []:
                        text = re.sub(r"\s+", " ", item.text).strip()
                        if not text:
                            continue
                        abs_start = float(item.start_time) + start_sec + offset_sec
                        abs_end = float(item.end_time) + start_sec + offset_sec
                        segments.append(
                            TranscriptSegment(start=abs_start, end=abs_end, text=text)
                        )
                asr_progress()
    except KeyboardInterrupt as exc:
        raise TranscriptionInterrupted(segments) from exc
    finally:
        transformers_logger.setLevel(previous_transformers_level)

    return segments


def transcribe_with_whisper(
    video_path: Path,
    model_name: str = DEFAULT_WHISPER_MODEL,
    language: str | None = DEFAULT_LANGUAGE,
    device: str = DEFAULT_ASR_DEVICE,
    dtype: str = DEFAULT_ASR_DTYPE,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> list[TranscriptSegment]:
    """Transcreve com faster-whisper, mantendo tempos de cada palavra."""
    if device != "cuda" or dtype != "float16":
        raise ValueError("A transcrição requer CUDA e float16.")
    _register_windows_cuda_dll_directories()
    try:
        from faster_whisper import WhisperModel
        from faster_whisper.utils import _MODELS
    except ImportError as exc:
        raise RuntimeError("Instale faster-whisper para usar --asr-backend whisper.") from exc

    _prepare_huggingface_cache(_MODELS.get(model_name, model_name))
    waveform = decode_audio_16k(video_path, start_sec=start_sec, end_sec=end_sec)
    if not waveform.size:
        return []
    duration_ms = max(1, round(len(waveform) / 16))
    language_code = language.strip().lower().split("-")[0] if language else None
    segments: list[TranscriptSegment] = []
    with alive_bar(duration_ms, title="Transcrevendo comentários", enrich_print=False) as progress:
        model = WhisperModel(model_name, device="cuda", compute_type="float16")
        results, _ = model.transcribe(
            waveform, language=language_code, beam_size=5,
            word_timestamps=True, vad_filter=False,
            initial_prompt=_speech_context(language),
        )
        completed_ms = 0
        try:
            for result in results:
                words = getattr(result, "words", None)
                if words:
                    for word in words:
                        text = word.word.strip()
                        if text:
                            segments.append(TranscriptSegment(
                                start_sec + word.start, start_sec + word.end, text
                            ))
                elif result.text.strip():
                    segments.append(TranscriptSegment(
                        start_sec + result.start, start_sec + result.end, result.text.strip()
                    ))
                current_ms = min(duration_ms, max(completed_ms, round(result.end * 1000)))
                progress(current_ms - completed_ms)
                completed_ms = current_ms
        except KeyboardInterrupt as exc:
            raise TranscriptionInterrupted(segments) from exc
        progress(duration_ms - completed_ms)
    return segments


def extract_transcript(
    video_path: Path,
    subtitle_path: Path | None = None,
    asr_model: str | None = None,
    language: str | None = DEFAULT_LANGUAGE,
    device: str = DEFAULT_ASR_DEVICE,
    dtype: str = DEFAULT_ASR_DTYPE,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    video_title: str | None = None,
    backend: str = DEFAULT_ASR_BACKEND,
) -> list[TranscriptSegment]:
    """Obtém a transcrição via legenda (.vtt/.srt), faster-whisper ou Qwen3-ASR."""
    if device != "cuda":
        raise ValueError("A transcrição aceita exclusivamente device='cuda'; CPU e auto estão desativados.")

    if subtitle_path is not None and subtitle_path.exists():
        segments = parse_subtitle_file(
            subtitle_path,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        if segments:
            return segments

    if backend == "whisper":
        return transcribe_with_whisper(
            video_path, model_name=asr_model or DEFAULT_WHISPER_MODEL, language=language,
            device=device, dtype=dtype, start_sec=start_sec, end_sec=end_sec,
        )
    if backend != "qwen":
        raise ValueError(f"Backend de transcrição desconhecido: {backend}")

    return transcribe_video_audio(
        video_path=video_path,
        model_name=asr_model or DEFAULT_ASR_MODEL,
        language=language,
        device=device,
        dtype=dtype,
        start_sec=start_sec,
        end_sec=end_sec,
        video_title=video_title,
    )
