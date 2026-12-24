# Transkibera

A self-hosted web app for transcribing audio and video files, built on
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). Upload a file,
get a transcript back in the browser, and export it as SRT.

## Features

- Drag-and-drop upload of common audio/video formats (mp3, mp4, wav, m4a,
  ogg, flac, webm, mkv, avi, mov, wma, aac, and more); transcription starts
  as soon as a file is added, and the spoken language is detected
  automatically
- Live recording straight from the browser microphone: the audio is
  streamed to the server and transcribed in ~20s chunks while you're still
  talking, so only the last chunk (plus speaker identification)
  remains when you press stop. The recording itself can be downloaded too
- Uses Whisper `large-v3-turbo`, which on CPU is both more accurate and
  about 1.75x faster than `medium`; the model isn't user-selectable
- Uploaded files are transcribed with faster-whisper's batched pipeline,
  and the transcript shows up while it runs
- Running jobs show how many percent are done and roughly how long is left,
  speaker identification included. For a live recording this starts when you
  press stop. The estimate adapts to the speed of the machine
- Speaker diarization via
  [pyannote.audio](https://github.com/pyannote/pyannote-audio) — labels
  each segment with the speaker it overlaps most, color-coded consistently
  in both the web preview and the exported SRT
- Optional "Skapa anteckningar" button that turns a finished transcript into
  Swedish meeting notes of at most about two A4 pages via the
  [Anthropic API](https://www.anthropic.com/api): a summary, each topic with
  its decisions, and a list of who does what by when. A formal protocol with
  numbered paragraphs (§) can be chosen instead. When diarization was used, it
  first helps you put names to the speakers: it asks questions like "Vem
  berättade om offerten från tryckeriet?", plays a short clip of each voice,
  and lets you pick from the people who attended
- The notes can be corrected right on the page, then downloaded as a Word file
  or opened in Startskottet, which suggests tasks from them. They are not kept
  here: they are gone when the server restarts
- Idle model eviction to keep memory usage low when the app isn't in use
- Runs in Docker, capped to a configurable CPU/RAM budget

## Running

```bash
docker compose up -d
```

The app listens on port 3005 by default (see `docker-compose.yml`).

### Speaker diarization

Diarization runs on every transcription when `HF_TOKEN` is set, and is
skipped otherwise. To enable it:

1. Accept the gated model terms on Hugging Face for
   [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1)
   and [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0).
2. Create a Hugging Face access token.
3. Set it as `HF_TOKEN` in your environment before starting the container:

   ```bash
   HF_TOKEN=hf_xxx docker compose up -d
   ```

`pyannote`/`torch` are imported lazily, so idle memory use is unaffected
until diarization is actually used.

### Meeting notes

"Skapa anteckningar" needs an [Anthropic API key](https://console.anthropic.com/)
as `ANTHROPIC_API_KEY` in your environment before starting the container:

```bash
ANTHROPIC_API_KEY=sk-ant-xxx docker compose up -d
```

Note that the transcript text, and the meeting details you type in (names,
place, agenda notes), are sent to Anthropic's API. The audio is not: the voice
clips are played from the file in your own browser, so they are only available
until the page is reloaded.

Set `STARTSKOTTET_URL` to show the "Skicka till Startskottet" button. It opens
`<STARTSKOTTET_URL>/uppgifter?transkibera=<job id>`, and Startskottet then reads
the notes from the `summary` field of `/status/<job id>`, with any corrections
made on the page.

## Configuration

Environment variables (set in `docker-compose.yml`):

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `large-v3-turbo` | Whisper model used for all transcription |
| `WHISPER_COMPUTE` | `int8` | faster-whisper compute type |
| `WHISPER_CPU_THREADS` | `1` | CPU threads per transcription job |
| `WHISPER_IDLE_UNLOAD_SECONDS` | `600` | Seconds of inactivity before unloading a model |
| `WHISPER_BATCH_SIZE` | `8` | Batch size for transcribing uploaded files |
| `LIVE_CHUNK_SECONDS` | `20` | How much new audio a live recording collects before each transcription pass |
| `LIVE_MAX_SECONDS` | `14400` | Maximum length of a live recording |
| `HF_TOKEN` | unset | Hugging Face token, required for diarization |
| `ANTHROPIC_API_KEY` | unset | Anthropic API key, required for the "Skapa anteckningar" button |
| `ANTHROPIC_MODEL` | `claude-sonnet-5` | Model used to write the meeting notes |
| `ANTHROPIC_HINT_MODEL` | `claude-haiku-4-5-20251001` | Cheaper model used for the questions about who each speaker is |
| `STARTSKOTTET_URL` | unset | Base URL of Startskottet; shows the "Skicka till Startskottet" button |

## License

MIT
