<p align="center">
  <img src="public/images/chessframe.svg" alt="ChessFrame" width="180">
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

# ChessFrame

A Python CLI that extracts games, puzzle positions, and commentary from local chess videos or YouTube.

Model inference and transcription require CUDA.

Audio transcription uses faster-whisper (`large-v3-turbo`) by default on CUDA, with word-level
timestamps and automatic language detection. The first run downloads the model weights.
Audio/video decoding and other data preparation may still use the CPU. Transcripts may still
contain recognition errors.

For an alternative multilingual model, select Qwen3-ASR-0.6B with `--asr-backend qwen` (which also
uses its ForcedAligner on CUDA), or choose a different CTranslate2-compatible Whisper model with
`--asr-model`. For example:

```bash
chessframe "path/to/game.mp4" --asr-backend qwen --language pt
```

The complete recognized transcript is saved beside the PGN as
`<video-name>.transcricao.srt`, including speech between games and after the
last detected move. The PGN retains speech during tracking gaps in a timestamped
comment marked `Posição indeterminada`. The SRT is also saved if no games are
detected. `--max-comment-tail` enables a limited PGN comment window.

The detector samples at `--fps` on quiet boards and increases sampling when
the board changes. It uses square colors and detection confidence alongside
chess legality. The PGN records visual backtracks in `ChessFrameAnalysisAt`, and
possible reviews in `ChessFrameReviewOf` and `ChessFrameReviewAt`. Legacy
`Video2PGN*` headers remain available. Review comments
with a uniquely matching position are added to the original game with their
review timestamp. Classification can remain uncertain on some recordings.
Speech models receive a short general description of a chess lesson, without a
term list or automatic word substitution. Recognition quality can vary by audio.

## Installation and usage

```bash
python -m pip install -e .
chessframe "path/to/game.mp4"
```

The video can be stored in any directory. By default, the PGN is saved to `pgn/<video-name>.pgn`. To choose an output directory or file:

```bash
chessframe "path/to/game.mp4" --output-dir "results"
chessframe "https://www.youtube.com/watch?v=ID" --output "results/game.pgn"
```

The `video2pgn` command and Python imports are available as migration aliases.
If the old distribution is installed in your environment, uninstall
`video2pgn` before installing this checkout to avoid overlapping entry points.
Keep the existing cache directory to reuse its data.

## Puzzles

ChessFrame checks for both games and puzzles by default. Just pass the video
path. Use `--mode games` or `--mode puzzles` to limit the output.

```bash
chessframe lesson.mp4
```

The output name is the base for the companion files.

```bash
chessframe lesson.mp4 --mode puzzles --start 130 --end 165 --orientation black --puzzle-turn white
```

- `.puzzles.json` lists timestamps in seconds, possible orientations and sides
  to move, uncertain FEN fields, and the line or round in the companion files.
- `.puzzles.fen` contains one complete initial FEN per exported position.
  Counters start at `0 1`. A position whose orientation, side to move, castling
  rights, or en passant square remain ambiguous is recorded in the JSON.
- `.puzzles.pgn` contains the moves demonstrated in the video starting
  from each exported FEN where a continuation was recognized.

Detection uses stable positions outside tracked games and reviews, and a
recognized legal continuation helps establish the side to move. A static
position in automatic mode may be recorded as a candidate. In puzzle mode you
can supply the orientation and side to move when they are clear from the lesson.
An evaluation panel can also belong to a review, so mixed videos may require
reviewing candidates. The SRT stays separate from both PGN and FEN.

Detections, the PGN timeline, puzzles, and the transcript are cached independently
under `.cache/chessframe/`. Existing entries in `.cache/video2pgn/` are read
when their settings match.

- `--retrack` reuses detections and rebuilds the PGN timeline.
- `--retranscribe` refreshes the transcript using the selected source.
- `--no-cache` runs without reading or writing the cache.
- `--debug` writes a JSON diagnostic and frame captures beside the output PGN.
- `--test-tag` / `--no-test-tag` (enabled by default; alias `--tag-teste`) appends the model name to default exported filenames and records the vision/ASR models in the PGN headers and `.puzzles.json` manifest.

To reuse a previously generated SRT, pass it with `--subtitles`.

## License

Distributed under the MIT License. You may modify and redistribute the project under its terms, retaining the copyright and permission notices that identify **Video2PGN** as the original project.
