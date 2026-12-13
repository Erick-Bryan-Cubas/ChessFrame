<p align="center">
  <img src="public/images/video2pgn.svg" alt="Video2PGN" width="180">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  &nbsp;
  <img src="https://img.shields.io/badge/Ultralytics-YOLO-111F68?style=flat-square" alt="Ultralytics YOLO">
  &nbsp;
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
  <br><br>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy">
  &nbsp;
  <img src="https://img.shields.io/badge/python--chess-PGN-2E8B57?style=flat-square" alt="python-chess">
  <br><br>
  <img src="https://img.shields.io/badge/Qwen3--ASR-Speech%20Recognition-D97706?style=flat-square" alt="Qwen3-ASR">
  &nbsp;
  <img src="https://img.shields.io/badge/yt--dlp-Video%20Download-8A2BE2?style=flat-square" alt="yt-dlp">
</p>

# Video2PGN

A Python CLI that extracts chess moves from local videos or YouTube and exports them as PGN, including timestamps and transcribed commentary.

Model inference and transcription require CUDA.

Audio transcription uses Qwen3-ASR-0.6B with its ForcedAligner to keep spoken comments aligned to
chess moves. The first run downloads both model weights. ASR and alignment inference use CUDA, with
automatic language detection by default. Audio/video decoding and other data preparation may still
use the CPU. Transcripts may still contain recognition errors.

For an alternative multilingual model, select faster-whisper with
`--asr-backend whisper`. It defaults to `large-v3-turbo`; select a different
CTranslate2-compatible Whisper model with `--asr-model`. Both backends use CUDA.
For example:

```bash
video2pgn "path/to/game.mp4" --asr-backend whisper --language pt
```

The complete recognized transcript is saved beside the PGN as
`<video-name>.transcricao.srt`, including speech between games and after the
last detected move. The PGN retains speech during tracking gaps in a timestamped
comment marked `Posição indeterminada`. The SRT is also saved if no games are
detected. `--max-comment-tail` enables a limited PGN comment window.

The detector samples at `--fps` on quiet boards and increases sampling when
the board changes. It uses square colors and detection confidence alongside
chess legality. The PGN records visual backtracks in `Video2PGNAnalysisAt`, and
possible reviews in `Video2PGNReviewOf` and `Video2PGNReviewAt`. Review comments
with a uniquely matching position are added to the original game with their
review timestamp. Classification can remain uncertain on some recordings.
Speech models receive a short general description of a chess lesson, without a
term list or automatic word substitution. Recognition quality can vary by audio.

## Installation and usage

```bash
pip install -e .
video2pgn "path/to/game.mp4"
```

The video can be stored in any directory. By default, the PGN is saved to `pgn/<video-name>.pgn`. To choose an output directory or file:

```bash
video2pgn "path/to/game.mp4" --output-dir "results"
video2pgn "https://www.youtube.com/watch?v=ID" --output "results/game.pgn"
```

Detections, the PGN timeline, and the transcript are cached independently under
`.cache/video2pgn/`.

- `--retrack` reuses detections and rebuilds the PGN timeline.
- `--retranscribe` refreshes the transcript using the selected source.
- `--no-cache` runs without reading or writing the cache.
- `--debug` writes a JSON diagnostic and frame captures beside the output PGN.

To reuse a previously generated SRT, pass it with `--subtitles`.

## License

Distributed under the MIT License. You may modify and redistribute the project under its terms, retaining the copyright and permission notices that identify **Video2PGN** as the original project.
