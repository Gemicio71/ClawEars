# ClawEars 🦞👂

Voice Activity Detection ears for OpenClaw.

Give your OpenClaw instance an auditory sense — detects speech via microphone, records audio, and prepares it for STT transcription.

## Hardware

- eMeet C960 HD Webcam (built-in microphone)
- Onboard ALC3246 audio (speaker output)

## Components

- `vad_listener.py` — Real-time VAD using webrtcvad, records speech segments as WAV files
- `requirements.txt` — Python dependencies

## Usage

```bash
python3 vad_listener.py
```

### Options

- `--threshold 0-3` — VAD aggressiveness (default: 1)
- `--silence-frames 50` — Silence frames to stop recording (default: 50 = 1.5s)
- `--speech-frames 3` — Speech frames to start recording (default: 3 = 90ms)
- `--list-devices` — List available audio input devices

## Pipeline (planned)

```
Microphone → VAD detection → Record → Whisper STT → OpenClaw agent → edge-tts → Speaker
```
