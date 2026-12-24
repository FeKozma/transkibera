import gc
import io
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
import wave
import zipfile
from pathlib import Path

import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel, decode_audio
from flask import Flask, jsonify, make_response, render_template, request, send_file

import notes

app = Flask(__name__)

ALLOWED_EXTENSIONS = {
    ".mp3", ".mp4", ".wav", ".m4a", ".ogg", ".flac",
    ".webm", ".mkv", ".avi", ".mov", ".wma", ".aac",
}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v", ".flv", ".ts", ".mts"}
# large-v3-turbo is both more accurate and ~1.75x faster than "medium" on
# this CPU, so it is the only model offered; not user-selectable.
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE", "int8")
# Runs transcription on a single CPU thread by default so a job can't hog every
# core on the (shared) host. Slower per job, much lighter on the machine.
CPU_THREADS = int(os.environ.get("WHISPER_CPU_THREADS", "1"))
# Unload cached models after this many seconds of inactivity to free the RAM
# they hold while idle (large-v3-turbo alone is ~1.6GB).
IDLE_UNLOAD_SECONDS = int(os.environ.get("WHISPER_IDLE_UNLOAD_SECONDS", "600"))
MODELS_DIR = "/models"
# Uploaded files are transcribed with faster-whisper's batched pipeline, which
# decodes several 30s windows at once (~1.4x faster than sequential on this CPU).
BATCH_SIZE = int(os.environ.get("WHISPER_BATCH_SIZE", "8"))

# Live recording: the browser streams 16 kHz mono int16 PCM while recording and
# a per-session worker transcribes it in chunks of roughly this many seconds.
LIVE_SAMPLE_RATE = 16000
LIVE_CHUNK_SECONDS = float(os.environ.get("LIVE_CHUNK_SECONDS", "20"))
LIVE_MAX_SECONDS = int(os.environ.get("LIVE_MAX_SECONDS", str(4 * 3600)))
# A session that receives no audio for this long (tab closed, network gone) is
# finalized as if the user had pressed stop.
LIVE_IDLE_TIMEOUT = 120

# pyannote's pretrained pipeline is gated on Hugging Face: an account must
# accept the terms at huggingface.co/pyannote/speaker-diarization-3.1 (and
# .../segmentation-3.0) and generate a read token, passed in here as HF_TOKEN.
DIARIZATION_MODEL = os.environ.get("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
HF_TOKEN = os.environ.get("HF_TOKEN")
DIARIZATION_KEY = "__diarization__"
SPEAKER_COLORS = ["#7c6fff", "#4ade80", "#facc15", "#f87171", "#38bdf8", "#f472b6", "#fb923c", "#a3e635"]

# Turns a finished transcript into meeting notes via the Anthropic API. Off
# unless ANTHROPIC_API_KEY is set.
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")
ANTHROPIC_HINT_MODEL = os.environ.get("ANTHROPIC_HINT_MODEL", "claude-haiku-4-5-20251001")
# Caps on transcript size sent per API call. The hint model has the smaller
# context window, and doesn't need the whole meeting to tell speakers apart. The
# notes do need all of it: 400k characters is well over the longest recording.
MAX_HINT_CHARS = 120_000
MAX_NOTES_CHARS = 400_000
# The model's thinking counts towards this too, so it is far more than two pages
# of notes need.
NOTES_MAX_TOKENS = 16_000

# Base URL of Startskottet, which turns meeting notes into tasks. The "Skicka
# till Startskottet" button is hidden unless this is set.
STARTSKOTTET_URL = os.environ.get("STARTSKOTTET_URL", "").rstrip("/")

_anthropic_client = None

_models: dict[str, object] = {}
_last_used: dict[str, float] = {}
_models_lock = threading.Lock()

# upload_id -> { path, received, total, ext }
pending_uploads: dict[str, dict] = {}
jobs: dict[str, dict] = {}

# jobs are processed one at a time by a single background worker
job_queue: "queue.Queue[tuple]" = queue.Queue()

# job_id -> live recording session state (see _live_worker)
live_sessions: dict[str, dict] = {}

# Seconds of work per second of audio for each step of a job, as measured on 6
# CPU threads. Only a starting point: see Progress._learn.
_step_rates = {
    "prepare": 0.025,
    "transcribe": 0.25,
    "transcribe_rest": 0.5,
    "segmentation": 0.02,
    "embeddings": 0.7,
}


class Progress:
    """How far a job has come and how long it has left. Steps are weighed by the
    time they are expected to take, so 50% means that half the wait is over."""

    def __init__(self, steps: dict[str, float]):
        """steps maps each step, in order, to the seconds of audio it handles."""
        self._lock = threading.Lock()
        self._audio = steps
        self._ahead = {step: _step_rates[step] * seconds for step, seconds in steps.items()}
        self._step = None
        self._expected = 0.0
        self._left = 0.0
        self._percent = 0
        self._started = self._step_started = self._updated = time.monotonic()

    def update(self, step: str, fraction: float) -> None:
        """Reports how much of a step is done (0-1). Steps before it are over."""
        with self._lock:
            now = time.monotonic()
            if step != self._step:
                while step in self._ahead:
                    self._expected = self._ahead.pop(next(iter(self._ahead)))
                self._step, self._step_started = step, now
            elapsed = now - self._step_started
            fraction = min(1.0, fraction)
            total = self._expected
            if fraction > 0:
                # Go by the actual speed as soon as there is enough to judge by.
                weight = min(1.0, 4 * fraction)
                total = weight * elapsed / fraction + (1 - weight) * total
            self._left = total * (1 - fraction)
            self._updated = now
            if fraction == 1:
                self._learn(step, elapsed)

    def _learn(self, step: str, elapsed: float) -> None:
        """Adjusts the expected speed to this machine for the jobs that follow.
        Short clips are mostly overhead and say little about the speed."""
        if self._audio[step] >= 60:
            _step_rates[step] = (_step_rates[step] + elapsed / self._audio[step]) / 2

    def snapshot(self) -> dict:
        with self._lock:
            now = time.monotonic()
            # Results arrive minutes apart, so count down in between.
            left = max(0.0, self._left - (now - self._updated)) + sum(self._ahead.values())
            elapsed = now - self._started
            percent = int(100 * elapsed / (elapsed + left)) if left else 99
            # A lowered estimate of the speed must not make it go backwards.
            self._percent = max(self._percent, min(99, percent))
            return {"percent": self._percent, "seconds_left": round(left)}


def get_model() -> WhisperModel:
    model_name = WHISPER_MODEL
    with _models_lock:
        if model_name not in _models:
            _models[model_name] = WhisperModel(
                model_name,
                device="cpu",
                compute_type=COMPUTE_TYPE,
                download_root=MODELS_DIR,
                cpu_threads=CPU_THREADS,
                num_workers=1,
            )
        _last_used[model_name] = time.monotonic()
    return _models[model_name]


def _touch_model(model_name: str = WHISPER_MODEL) -> None:
    with _models_lock:
        _last_used[model_name] = time.monotonic()


def _model_evictor() -> None:
    while True:
        time.sleep(60)
        evicted = False
        with _models_lock:
            now = time.monotonic()
            for name in list(_models.keys()):
                if now - _last_used.get(name, now) > IDLE_UNLOAD_SECONDS:
                    del _models[name]
                    del _last_used[name]
                    evicted = True
        if evicted:
            gc.collect()


threading.Thread(target=_model_evictor, daemon=True).start()


def get_diarization_pipeline():
    with _models_lock:
        if DIARIZATION_KEY not in _models:
            # Imported lazily: pyannote pulls in torch, which is a much
            # heavier/larger runtime than faster-whisper's ctranslate2 backend,
            # so we only pay for it once diarization is actually requested.
            import torch
            from pyannote.audio import Pipeline
            from pyannote.audio.core.task import Problem, Resolution, Specifications
            from torch.torch_version import TorchVersion

            torch.set_num_threads(CPU_THREADS)
            # torch>=2.6 defaults torch.load to weights_only=True, which rejects
            # these classes stored in pyannote's checkpoints. Allowlist just them
            # rather than disabling the check altogether.
            with torch.serialization.safe_globals([TorchVersion, Problem, Resolution, Specifications]):
                pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, use_auth_token=HF_TOKEN)
            pipeline.to(torch.device("cpu"))
            _models[DIARIZATION_KEY] = pipeline
        _last_used[DIARIZATION_KEY] = time.monotonic()
    return _models[DIARIZATION_KEY]


def diarize(audio_path: str, progress: Progress) -> list[tuple[float, float, str]]:
    import torch

    pipeline = get_diarization_pipeline()
    # pyannote opens files with libsndfile, which can't read m4a, aac, wma or
    # video containers. Decoding with faster-whisper (PyAV) instead means any
    # file that can be transcribed can also have its speakers identified.
    audio = decode_audio(audio_path, sampling_rate=16000)
    waveform = torch.from_numpy(audio).unsqueeze(0)

    def hook(step, artifact, file=None, total=None, completed=None):
        if total and step in ("segmentation", "embeddings"):
            progress.update(step, completed / total)

    diarization = pipeline({"waveform": waveform, "sample_rate": 16000}, hook=hook)
    turns = [(turn.start, turn.end, speaker) for turn, _, speaker in diarization.itertracks(yield_label=True)]
    _touch_model(DIARIZATION_KEY)
    return turns


def _identify_speakers(lines: list[dict], audio_path: str,
                       progress: Progress) -> tuple[dict[str, str], str | None]:
    """Labels lines with speakers; returns (speaker colors, warning). Speakers
    are an extra on top of the transcript, so when identifying them fails the
    transcript is kept without them instead of being lost."""
    try:
        return _assign_speakers(lines, diarize(audio_path, progress)), None
    except Exception as e:
        traceback.print_exc()
        return {}, f"Talare kunde inte identifieras: {e}"


def _assign_speakers(lines: list[dict], turns: list[tuple[float, float, str]]) -> dict[str, str]:
    """Labels each whisper segment with the diarization speaker it overlaps
    most with, renaming raw pyannote labels to "Talare 1", "Talare 2"... in
    order of first appearance. Returns a {label: color} map for display."""
    speaker_order: list[str] = []
    for seg in lines:
        best_speaker, best_overlap = None, 0.0
        for start, end, speaker in turns:
            overlap = min(seg["end_s"], end) - max(seg["start_s"], start)
            if overlap > best_overlap:
                best_overlap, best_speaker = overlap, speaker
        if best_speaker is None:
            seg["speaker"] = None
            continue
        if best_speaker not in speaker_order:
            speaker_order.append(best_speaker)
        seg["speaker"] = f"Talare {speaker_order.index(best_speaker) + 1}"

    return {
        f"Talare {i + 1}": SPEAKER_COLORS[i % len(SPEAKER_COLORS)]
        for i in range(len(speaker_order))
    }


def get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic  # imported lazily so the app still starts if unused

        _anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    return _anthropic_client


def _cap_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n…[avkortat]"


def _named_transcript(job: dict, speaker_names: dict) -> str:
    lines = []
    for seg in job.get("segments", []):
        speaker = seg.get("speaker")
        if speaker:
            name = (speaker_names.get(speaker) or "").strip() or speaker
            lines.append(f"{name}: {seg['text']}")
        else:
            lines.append(seg["text"])
    return "\n".join(lines)


def extract_audio(video_path: str) -> str:
    out = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
    out.close()
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path,
         "-vn", "-ar", "16000", "-ac", "1", "-b:a", "64k", out.name],
        check=True, capture_output=True,
    )
    return out.name


def _segment_dict(start: float, end: float, text: str) -> dict:
    return {"start": _fmt(start), "end": _fmt(end), "start_s": start, "end_s": end, "text": text.strip()}


def _finished_job(lines: list[dict], language: str, duration: float, speaker_colors: dict,
                  warning: str | None = None) -> dict:
    text = "\n".join(
        (f"{s['speaker']}: {s['text']}" if s.get("speaker") else s["text"]) for s in lines
    )
    return {
        "status": "done",
        "text": text,
        "segments": lines,
        "language": language,
        "duration": round(duration, 1),
        "speaker_colors": speaker_colors,
        "warning": warning,
    }


def run_transcription(job_id: str, file_path: str, language: str | None, is_video: bool, diarize_flag: bool = False):
    audio_path = None
    jobs[job_id]["status"] = "processing"
    try:
        if is_video:
            jobs[job_id]["status_text"] = "Extraherar ljud från video…"
            audio_path = extract_audio(file_path)
            transcribe_path = audio_path
        else:
            transcribe_path = file_path

        jobs[job_id]["status_text"] = "Transkriberar…"
        audio = decode_audio(transcribe_path, sampling_rate=16000)
        duration = len(audio) / 16000
        steps = ["prepare", "transcribe"] + (["segmentation", "embeddings"] if diarize_flag else [])
        progress = jobs[job_id]["progress"] = Progress(dict.fromkeys(steps, duration))
        progress.update("prepare", 0)
        model = get_model()
        segments, info = BatchedInferencePipeline(model).transcribe(
            audio,
            language=language or None,
            beam_size=5,
            batch_size=BATCH_SIZE,
            # The batched pipeline defaults to one segment per ~30s VAD chunk;
            # timestamps give sentence-sized segments, which SRT and speaker
            # assignment both need.
            without_timestamps=False,
        )

        del audio  # large, and not needed while decoding
        progress.update("prepare", 1)
        progress.update("transcribe", 0)

        # Segments are published as they arrive so the browser can show the
        # transcript while the rest is decoded.
        lines: list[dict] = []
        jobs[job_id]["segments"] = lines
        for s in segments:
            lines.append(_segment_dict(s.start, s.end, s.text))
            progress.update("transcribe", min(0.99, s.end / duration))
        progress.update("transcribe", 1)
        _touch_model()

        speaker_colors: dict[str, str] = {}
        warning = None
        if diarize_flag and lines:
            jobs[job_id]["status_text"] = "Identifierar talare…"
            speaker_colors, warning = _identify_speakers(lines, transcribe_path, progress)

        jobs[job_id] = _finished_job(lines, info.language, info.duration, speaker_colors, warning)
    except Exception as e:
        traceback.print_exc()
        jobs[job_id] = {"status": "error", "error": str(e)}
    finally:
        for p in [file_path, audio_path]:
            if p:
                try: os.unlink(p)
                except OSError: pass


def _fmt_srt(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    frac = seconds - int(seconds)
    return (f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}") + f".{int(frac*100):02d}"


def _build_srt(job: dict) -> str:
    colors = job.get("speaker_colors") or {}
    rows = []
    for i, seg in enumerate(job.get("segments", []), 1):
        speaker = seg.get("speaker")
        text = seg["text"]
        if speaker:
            text = f"{speaker}: {text}"
            color = colors.get(speaker)
            if color:
                text = f'<font color="{color}">{text}</font>'
        rows.append(str(i))
        rows.append(f"{_fmt_srt(seg['start_s'])} --> {_fmt_srt(seg['end_s'])}")
        rows.append(text)
        rows.append("")
    return "\n".join(rows)


def _sanitize_filename(name: str, ext: str) -> str:
    name = os.path.basename(name or "transkribering")
    name = re.sub(r'[\\/:"*?<>|\r\n]+', "_", name)
    if "." in name:
        name = name.rsplit(".", 1)[0]
    return f"{name}.{ext}"


def _queue_worker():
    while True:
        job_id, file_path, language, is_video, diarize_flag = job_queue.get()
        try:
            run_transcription(job_id, file_path, language, is_video, diarize_flag)
        finally:
            job_queue.task_done()


threading.Thread(target=_queue_worker, daemon=True).start()


def _live_transcribe_chunk(session: dict, audio: np.ndarray, final: bool) -> int:
    """Transcribes the uncommitted audio buffer and appends finished segments
    to the job. Unless this is the final pass, the last segment is held back
    (it may be cut off mid-sentence) and re-transcribed with the next chunk.
    Returns the number of samples that were committed."""
    model = get_model()
    segments, info = model.transcribe(
        audio,
        language=session["language"],
        beam_size=5,
        vad_filter=True,
        # Carry over the tail of what has been said so far, so wording and
        # punctuation stay consistent across chunk boundaries.
        initial_prompt=session["prompt"] or None,
    )
    segments = list(segments)
    _touch_model()
    if session["language"] is None and segments:
        # Lock in the detected language so later chunks don't flip-flop.
        # Chunks with only silence say nothing about the language, so wait
        # for one with speech.
        session["language"] = info.language
        session["detected_language"] = info.language

    if final:
        keep, committed = segments, len(audio)
    elif len(segments) >= 2:
        keep = segments[:-1]
        committed = int(segments[-1].start * LIVE_SAMPLE_RATE)
    elif not segments:
        # Only silence: drop it, keeping a second in case speech is starting.
        keep, committed = [], max(0, len(audio) - LIVE_SAMPLE_RATE)
    elif len(audio) >= 2 * LIVE_CHUNK_SECONDS * LIVE_SAMPLE_RATE:
        # One long unbroken segment; commit it rather than letting the buffer grow.
        keep, committed = segments, len(audio)
    else:
        keep, committed = [], 0

    offset = session["offset_s"]
    lines = jobs[session["job_id"]]["segments"]
    for seg in keep:
        if seg.text.strip():
            lines.append(_segment_dict(offset + seg.start, offset + seg.end, seg.text))
    if keep:
        session["prompt"] = " ".join(l["text"] for l in lines[-8:])[-400:]
    return committed


def _stop_live(session: dict) -> None:
    """Ends the recording; the worker then finishes the job. Call with the
    session's cond held."""
    if session["stopped"]:
        return
    recorded = session["total_bytes"] / 2 / LIVE_SAMPLE_RATE
    steps = {"transcribe_rest": len(session["buffer"]) / 2 / LIVE_SAMPLE_RATE}
    if session["diarize"]:
        steps |= {"segmentation": recorded, "embeddings": recorded}
    progress = Progress(steps)
    progress.update("transcribe_rest", 0)
    jobs[session["job_id"]].update(
        status="processing", status_text="Slutför transkribering…", progress=progress,
    )
    session["stopped"] = True
    session["cond"].notify()


def _live_worker(job_id: str) -> None:
    session = live_sessions[job_id]
    job = jobs[job_id]
    cond = session["cond"]
    chunk_bytes = int(LIVE_CHUNK_SECONDS * LIVE_SAMPLE_RATE) * 2
    try:
        while True:
            with cond:
                while not session["stopped"] and len(session["buffer"]) < chunk_bytes:
                    cond.wait(timeout=5)
                    if time.monotonic() - session["last_audio_at"] > LIVE_IDLE_TIMEOUT:
                        _stop_live(session)
                final = session["stopped"]
                pending = bytes(session["buffer"])

            if pending:
                audio = np.frombuffer(pending, dtype=np.int16).astype(np.float32) / 32768.0
                committed = _live_transcribe_chunk(session, audio, final)
                with cond:
                    del session["buffer"][: committed * 2]
                    session["offset_s"] += committed / LIVE_SAMPLE_RATE
            if final:
                break

        progress = job["progress"]
        progress.update("transcribe_rest", 1)
        lines = job["segments"]
        duration = session["total_bytes"] / 2 / LIVE_SAMPLE_RATE
        speaker_colors: dict[str, str] = {}
        warning = None
        if session["diarize"] and lines:
            job["status_text"] = "Identifierar talare…"
            wav_path = session["pcm_path"] + ".wav"
            session["wav_path"] = wav_path
            with open(session["pcm_path"], "rb") as src, wave.open(wav_path, "wb") as dst:
                dst.setnchannels(1)
                dst.setsampwidth(2)
                dst.setframerate(LIVE_SAMPLE_RATE)
                while block := src.read(1 << 20):
                    dst.writeframes(block)
            speaker_colors, warning = _identify_speakers(lines, wav_path, progress)

        language = session.get("detected_language") or session["language"] or ""
        jobs[job_id] = _finished_job(lines, language, duration, speaker_colors, warning)
    except Exception as e:
        traceback.print_exc()
        jobs[job_id] = {"status": "error", "error": str(e)}
    finally:
        live_sessions.pop(job_id, None)
        for path in (session["pcm_path"], session.get("wav_path")):
            if path:
                try: os.unlink(path)
                except OSError: pass


@app.route("/")
def index():
    return render_template("index.html", startskottet_url=STARTSKOTTET_URL)


@app.route("/upload-chunk", methods=["POST"])
def upload_chunk():
    upload_id  = request.form.get("upload_id")
    chunk_idx  = int(request.form.get("chunk_index", 0))
    total      = int(request.form.get("total_chunks", 1))
    ext        = request.form.get("ext", ".mp4").lower()
    chunk_data = request.files.get("chunk")

    if not upload_id or not chunk_data:
        return jsonify({"error": "Saknar data"}), 400

    if upload_id not in pending_uploads:
        tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
        tmp.close()
        pending_uploads[upload_id] = {
            "path": tmp.name, "received": set(),
            "total": total, "ext": ext,
        }

    info = pending_uploads[upload_id]
    # Append chunk at correct byte offset — we write sequentially so just append
    with open(info["path"], "ab") as f:
        f.write(chunk_data.read())
    info["received"].add(chunk_idx)

    return jsonify({"ok": True, "received": chunk_idx})


@app.route("/transcribe-assembled", methods=["POST"])
def transcribe_assembled():
    upload_id   = request.json.get("upload_id")
    language    = request.json.get("language") or None
    # Speakers are always identified when the server is set up for it.
    diarize_flag = bool(HF_TOKEN)

    if language == "auto":
        language = None

    info = pending_uploads.pop(upload_id, None)
    if not info:
        return jsonify({"error": "Okänd uppladdning"}), 404

    ext = info["ext"]
    if len(info["received"]) != info["total"]:
        return jsonify({"error": f"Ofullständig uppladdning: {len(info['received'])}/{info['total']} delar"}), 400

    is_video = ext in VIDEO_EXTENSIONS
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "status_text": f"Väntar i kö ({job_queue.qsize() + 1})…",
    }

    job_queue.put((job_id, info["path"], language, is_video, diarize_flag))

    return jsonify({"job_id": job_id})


@app.route("/live/start", methods=["POST"])
def live_start():
    data = request.json or {}
    language = data.get("language") or None
    diarize_flag = bool(HF_TOKEN)

    if language == "auto":
        language = None

    tmp = tempfile.NamedTemporaryFile(suffix=".pcm", delete=False)
    tmp.close()
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "recording",
        "status_text": "Spelar in…",
        "segments": [],
    }
    live_sessions[job_id] = {
        "job_id": job_id,
        "language": language,
        "diarize": diarize_flag,
        "pcm_path": tmp.name,
        "buffer": bytearray(),
        "offset_s": 0.0,
        "total_bytes": 0,
        "next_seq": 0,
        "prompt": "",
        "stopped": False,
        "last_audio_at": time.monotonic(),
        "cond": threading.Condition(),
    }
    threading.Thread(target=_live_worker, args=(job_id,), daemon=True).start()
    return jsonify({"job_id": job_id})


@app.route("/live/<job_id>/audio", methods=["POST"])
def live_audio(job_id: str):
    """Receives the next block of 16 kHz mono little-endian int16 PCM. Blocks
    carry a sequence number so a retried request is not appended twice."""
    session = live_sessions.get(job_id)
    if not session or session["stopped"]:
        return jsonify({"error": "Inspelningen är inte aktiv"}), 404

    seq = int(request.args.get("seq", -1))
    data = request.get_data()
    if len(data) % 2:
        return jsonify({"error": "Ogiltigt ljudformat"}), 400

    with session["cond"]:
        if seq != session["next_seq"]:
            if seq < session["next_seq"]:
                return jsonify({"ok": True, "duplicate": True})
            return jsonify({"error": f"Ljudblock saknas (väntade {session['next_seq']}, fick {seq})"}), 409
        if session["total_bytes"] + len(data) > LIVE_MAX_SECONDS * LIVE_SAMPLE_RATE * 2:
            return jsonify({"error": "Maximal inspelningslängd nådd"}), 413
        with open(session["pcm_path"], "ab") as f:
            f.write(data)
        session["buffer"].extend(data)
        session["total_bytes"] += len(data)
        session["next_seq"] += 1
        session["last_audio_at"] = time.monotonic()
        seconds = session["total_bytes"] / 2 / LIVE_SAMPLE_RATE
        jobs[job_id]["status_text"] = f"Spelar in… {_fmt(seconds).split('.')[0]}"
        session["cond"].notify()

    return jsonify({"ok": True})


@app.route("/live/<job_id>/stop", methods=["POST"])
def live_stop(job_id: str):
    session = live_sessions.get(job_id)
    if not session:
        return jsonify({"error": "Inspelningen är inte aktiv"}), 404
    with session["cond"]:
        _stop_live(session)
    return jsonify({"ok": True})


@app.route("/srt/<job_id>")
def download_srt(job_id: str):
    job = jobs.get(job_id)
    if not job or job.get("status") != "done":
        return jsonify({"error": "Ej klar"}), 404

    filename = request.args.get("filename", "transkribering.srt")
    filename = os.path.basename(filename).replace('"', "").replace("\r", "").replace("\n", "")
    if not filename.lower().endswith(".srt"):
        filename += ".srt"

    resp = make_response(_build_srt(job))
    resp.headers["Content-Type"] = "text/plain; charset=utf-8"
    resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return resp


@app.route("/download-zip", methods=["POST"])
def download_zip():
    data = request.json or {}
    fmt = data.get("format", "txt")
    items = data.get("items", [])

    if fmt not in ("txt", "srt"):
        return jsonify({"error": "Ogiltigt format"}), 400
    if not items:
        return jsonify({"error": "Inga filer valda"}), 400

    buf = io.BytesIO()
    used_names: set[str] = set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            job = jobs.get(item.get("job_id"))
            if not job or job.get("status") != "done":
                continue

            name = _sanitize_filename(item.get("filename"), fmt)
            base, dot_ext = name.rsplit(".", 1)
            n = 2
            while name in used_names:
                name = f"{base}_{n}.{dot_ext}"
                n += 1
            used_names.add(name)

            content = job["text"] if fmt == "txt" else _build_srt(job)
            zf.writestr(name, content)

    if not used_names:
        return jsonify({"error": "Inga klara filer att ladda ner"}), 400

    resp = make_response(buf.getvalue())
    resp.headers["Content-Type"] = "application/zip"
    resp.headers["Content-Disposition"] = 'attachment; filename="transkriberingar.zip"'
    return resp


@app.route("/speaker-hints/<job_id>", methods=["POST"])
def speaker_hints(job_id: str):
    job = jobs.get(job_id)
    if not job or job.get("status") != "done":
        return jsonify({"error": "Jobbet är inte klart"}), 404
    if not ANTHROPIC_API_KEY:
        return jsonify({"error": "AI-städning är inte konfigurerad på servern (ANTHROPIC_API_KEY saknas)"}), 400
    if not job.get("speaker_colors"):
        return jsonify({"error": "Talaridentifiering användes inte för den här filen"}), 400

    if job.get("speaker_hints"):
        return jsonify({"speakers": job["speaker_hints"]})

    transcript = _cap_text(job["text"], MAX_HINT_CHARS)
    prompt = (
        "Nedan är ett mötestranskript där talarna bara är märkta generiskt "
        "(Talare 1, Talare 2, osv) eftersom de inte kunde kännas igen automatiskt. "
        "Någon som var med på mötet ska nu peka ut vem som är vem. Hjälp till genom att "
        "för varje talaretikett ställa en fråga som den personen lätt kan svara på ur "
        "minnet, t.ex. \"Vem berättade om offerten från tryckeriet?\". Välj något "
        "konkret som just den talaren tog upp och som ingen annan talare också pratade "
        "om. Säger talaren för lite för en sådan fråga, fråga om det mest "
        "utmärkande som sades. Svara på svenska.\n\n"
        f"Transkript:\n{transcript}"
    )

    try:
        client = get_anthropic_client()
        response = client.messages.create(
            model=ANTHROPIC_HINT_MODEL,
            max_tokens=4000,
            tools=[{
                "name": "report_speaker_hints",
                "description": "Report identifying info for each speaker label found in the transcript.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "speakers": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {
                                        "type": "string",
                                        "description": "Exact speaker label as it appears in the transcript, e.g. 'Talare 1'",
                                    },
                                    "question": {
                                        "type": "string",
                                        "description": "One short Swedish question starting with 'Vem', whose answer is this speaker.",
                                    },
                                    "quotes": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                        "description": "1-2 short verbatim quotes from this speaker that back up the question.",
                                    },
                                    "name_guess": {
                                        "type": "string",
                                        "description": "The speaker's name, only if the transcript shows it: they introduce themselves, or are addressed by name and then answer. Otherwise an empty string.",
                                    },
                                    "name_reason": {
                                        "type": "string",
                                        "description": "At most six Swedish words on what shows the name, e.g. 'presenterar sig själv' or 'får frågan om affischerna'. Empty if name_guess is empty.",
                                    },
                                },
                                "required": ["label", "question", "quotes", "name_guess", "name_reason"],
                            },
                        },
                    },
                    "required": ["speakers"],
                },
            }],
            tool_choice={"type": "tool", "name": "report_speaker_hints"},
            messages=[{"role": "user", "content": prompt}],
        )
        tool_use = next(b for b in response.content if b.type == "tool_use")
        speakers = tool_use.input.get("speakers", [])
    except Exception as e:
        return jsonify({"error": f"AI-anropet misslyckades: {e}"}), 502

    job["speaker_hints"] = speakers
    return jsonify({"speakers": speakers})


@app.route("/summarize/<job_id>", methods=["POST"])
def summarize(job_id: str):
    job = jobs.get(job_id)
    if not job or job.get("status") != "done":
        return jsonify({"error": "Jobbet är inte klart"}), 404
    if not ANTHROPIC_API_KEY:
        return jsonify({"error": "AI-städning är inte konfigurerad på servern (ANTHROPIC_API_KEY saknas)"}), 400

    data = request.json or {}
    fmt = data.get("format") or notes.DEFAULT_FORMAT
    if fmt not in notes.FORMATS:
        return jsonify({"error": "Okänt format"}), 400

    def field(name: str) -> str:
        return (data.get(name) or "").strip()

    meta = {
        "type": field("meeting_type") or "Möte",
        "date": field("meeting_date"),
        "chair": field("chairperson"),
        "secretary": field("secretary"),
        "attendees": field("attendees"),
        "extra": field("extra_context"),
    }
    full_transcript = _named_transcript(job, data.get("speaker_names") or {})
    transcript = _cap_text(full_transcript, MAX_NOTES_CHARS)

    try:
        client = get_anthropic_client()
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=NOTES_MAX_TOKENS,
            output_config={"format": {"type": "json_schema", "schema": notes.NOTES_SCHEMA}},
            messages=[{"role": "user", "content": notes.build_prompt(transcript, meta)}],
        )
        # Anything else (cut off at max_tokens, refused) is not complete notes.
        # Say so rather than hand over a document with the end missing.
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"svaret blev inte komplett ({response.stop_reason})")
        content = json.loads("".join(b.text for b in response.content if b.type == "text"))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"AI-anropet misslyckades: {e}"}), 502

    warning = None
    if len(full_transcript) > MAX_NOTES_CHARS:
        warning = "Mötet var för långt för att läsas i sin helhet, så slutet saknas i anteckningarna."

    notes.fix_due_years(content, meta)
    notes.add_formalities(content, meta, fmt)

    job["summary_warning"] = warning
    _store_notes(job, content, meta, fmt, edited=False)
    return jsonify({"summary": job["summary"], "notes": job["notes"], "warning": warning})


def _store_notes(job: dict, content: dict, meta: dict, fmt: str, edited: bool) -> None:
    job["notes"] = {"content": content, "meta": meta, "format": fmt, "edited": edited}
    # What "Kopiera" gives, and what Startskottet reads through /status/<job_id>.
    job["summary"] = notes.render_text(content, meta, fmt)


@app.route("/notes/<job_id>", methods=["PUT"])
def save_notes(job_id: str):
    """Saves the notes as edited in the browser."""
    job = jobs.get(job_id)
    if not job or not job.get("notes"):
        return jsonify({"error": "Anteckningarna finns inte längre på servern"}), 404

    data = request.get_json(silent=True)
    try:
        if not isinstance(data, dict):
            raise ValueError("Ogiltiga anteckningar")
        content, meta = notes.clean(data.get("content"), data.get("meta"))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    _store_notes(job, content, meta, job["notes"]["format"], edited=True)
    return jsonify({"summary": job["summary"]})


@app.route("/notes/<job_id>.docx")
def download_notes(job_id: str):
    saved = (jobs.get(job_id) or {}).get("notes")
    if not saved:
        return jsonify({"error": "Anteckningarna finns inte längre på servern"}), 404

    meta, fmt = saved["meta"], saved["format"]
    name = " ".join(filter(None, [meta["date"], meta["type"], notes.FORMATS[fmt].lower()]))
    return send_file(
        io.BytesIO(notes.render_docx(saved["content"], meta, fmt)),
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        as_attachment=True,
        download_name=re.sub(r'[\\/:"*?<>|\r\n]+', "_", name) + ".docx",
    )


@app.route("/status/<job_id>")
def status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Okänt jobb"}), 404
    if "progress" in job:
        job = {**job, "progress": job["progress"].snapshot()}
    return jsonify(job)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3005, threaded=True)
