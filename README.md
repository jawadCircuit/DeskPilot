<div align="center">

<img src="assets/icon.png" alt="DeskPilot icon" width="96" />

# DeskPilot

**Your open computer-use copilot for Windows.**

[![Release](https://img.shields.io/github/v/release/jawadCircuit/DeskPilot?color=brightgreen)](https://github.com/jawadCircuit/DeskPilot/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Platform: Windows 10/11](https://img.shields.io/badge/platform-Windows%2010%20%7C%2011-0078D6.svg)](#requirements)
[![Python: 3.14](https://img.shields.io/badge/python-3.14-3776AB.svg)](#run-from-source--rebuild--test)
[![Stars](https://img.shields.io/github/stars/jawadCircuit/DeskPilot?style=flat)](https://github.com/jawadCircuit/DeskPilot/stargazers)

</div>

> **DeskPilot is an open-source alternative to OpenAI Skydive** — a free, bring-your-own-key computer-use agent that you run on your own PC. Describe a task in plain English and DeskPilot looks at your screen, then glides the mouse and types for you. Nothing leaves your machine except the model calls you configure, and you stay in control the whole time.

![DeskPilot Control page in dark theme](docs/screenshots/control_empty.png)

## Watch the 100-second explainer film

[![Animated preview of the DeskPilot film — the opening, the plan, Notepad typing a poem, the JSON step, the voice report, the control panel and the launch](docs/media/film-preview.gif)](https://github.com/jawadCircuit/DeskPilot/releases/download/v1.0.0/DeskPilot-Film-1080p-HQ.mp4)

A 100-second, 1920×1080 product film with an original soundtrack — rendered entirely from code with PySide6 and numpy. The GIF above is a 14-second fly-through of all eight scenes; here is the whole thing:

| ▶ Watch the film | Quality | Size |
| --- | --- | --- |
| **[Web MP4 (H.264, 1080p)](https://github.com/jawadCircuit/DeskPilot/raw/main/docs/media/DeskPilot-Film-1080p.mp4)** | crisp encode, lives in this repo | 8 MB |
| **[HQ cut (H.264, 1080p)](https://github.com/jawadCircuit/DeskPilot/releases/download/v1.0.0/DeskPilot-Film-1080p-HQ.mp4)** | higher bitrate, attached to the v1.0.0 release | 18 MB |

*(GitHub can't stream committed `.mp4` files inline, so the buttons download the film — open the downloaded file in any video player.)* A 3×3 storyboard overview is also available as **[film-poster.jpg](docs/media/film-poster.jpg)**.

## Why DeskPilot?

- **Open and yours.** MIT-licensed source, your own API key, your own settings. Swap providers whenever you like — no lock-in.
- **It actually drives Windows.** Curved cubic-Bezier mouse glides at ~120 Hz, Unicode typing with a light human rhythm, clicks, drags, scrolling and key combos — tuned to feel fast and smooth (a full-screen glide takes about 0.08 s, typing about 7 ms per character, with sliders to slow it down).
- **It sees what it does.** Every screenshot the model reads is mirrored in the **Live view** card, while a click-through banner and ripples show exactly where it is acting.
- **It talks back.** Real-time **Gemini Live** speech-to-speech voice, or an automatic **silent fallback** (mic → speech-to-text → reply → text-to-speech) for any other provider. Press **Start voice** and just talk.
- **It gets out of your way.** Move the mouse and the agent pauses instantly. **Ctrl+Alt+Q** is a global emergency stop that halts any task and turns voice off. A **Stop** button and a spoken "stop" work too.
- **One clean exe.** `DeskPilot.exe` — no installer, no console window, no Python needed on the target PC.
- **Monochrome, dark or light.** A calm black-and-white look with a single accent colour and a smooth crossfade between themes.

<table>
<tr>
<td width="50%"><img src="docs/screenshots/voice_silent.png" alt="Voice page: silent fallback engine speaking" /></td>
<td width="50%"><img src="docs/screenshots/control_empty_light.png" alt="Control page in light theme" /></td>
</tr>
<tr>
<td><img src="docs/screenshots/voice_live_tool.png" alt="Gemini Live voice running a computer task" /></td>
<td><img src="docs/screenshots/settings_connected.png" alt="Settings page with a connected provider" /></td>
</tr>
</table>

*(Screenshots are generated offscreen by the GUI test suite against local mock providers — the API key is always shown only as dots.)*

## Quick start

1. **Get the app** — download **[`DeskPilot.exe`](https://github.com/jawadCircuit/DeskPilot/releases/latest)** from Releases (one file, no installer), or build it yourself / run straight from source (see [Run from source / rebuild / test](#run-from-source--rebuild--test)). Windows SmartScreen may warn about a new unsigned exe — choose *More info → Run anyway*.
2. Open **Settings**, pick a provider and paste your API key:
   - **Google Gemini** (recommended) — unlocks native Gemini, real-time Gemini Live voice and Gemini speech models. Get a key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).
   - **OpenAI**, **OpenRouter**, **Groq** or **Custom (OpenAI-compatible)** — any server that speaks `/v1/chat/completions` (vLLM, LiteLLM, Together, Fireworks, …).
   - **Ollama / LM Studio** — run a local vision model, no API key needed.
3. Press **Test connection** — it also fetches the model list and auto-picks the best models.
4. Go to **Control**, type what you want — e.g. *"Open Notepad and write a poem"* — and press **Enter**.

## A closer look

| Page | What it does |
| --- | --- |
| **Control** | Type a task in plain English and watch it run. Live view mirrors each screenshot the model sees; quick suggestions get you started. |
| **Voice** | Talk with DeskPilot — Gemini Live or the silent fallback engine, 30 Gemini voices, push-to-talk with **Listen once**, and typing still works any time. |
| **Settings** | Providers, keys, models, mouse smoothness, typing speed, safety options and theme. Changes save automatically. |
| **Help** | A built-in three-step guide. |

## Voice

| Engine | When it is used | What it does |
| --- | --- | --- |
| **Gemini Live** | Native Gemini + key, or Gemini Live chosen explicitly | Real-time WebSocket voice session (`BidiGenerateContent`) with tools `run_computer_task` / `stop_computer_task`, so you can talk while a task runs. 30 Gemini voices. |
| **Silent fallback** | Automatic when Gemini Live cannot be used, fails to connect or drops as unstable; also any non-Gemini provider | Voice activity detection → speech-to-text → a small router decides *chat* vs *computer task* → reply through text-to-speech (Gemini TTS / OpenAI `tts` / `gpt-4o-mini-tts`) or plain text if the provider has no speech endpoint. |
| **Off** | No key, or chosen manually | Voice disabled; typed tasks still work. |

Engine choice: *Auto — Gemini Live, else silent* (default), *Gemini Live*, *Silent fallback*, *Off*. Voice starts listening the moment you press **Start voice** — no wake word needed.

Each message shows up **once**, even when the Live server is noisy: a typed message stays a single "You · typed" bubble, a reply is read from only one channel when it arrives twice, and the mic is held closed for 1.2 s after the reply audio ends so the speakers aren't sent back to Gemini as a new user turn. Self-echo turns picked up by the mic are detected and swallowed, and a computer task gets a single acknowledgement rather than a double reply.

## Your provider, your models

Model IDs are resolved automatically from the provider's list (or sensible defaults when none is cached) and can be overridden per role in Settings:

| Role | Gemini picks | OpenAI-compatible picks |
| --- | --- | --- |
| Agent (vision) | `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-flash-lite-latest` → `gemini-3.6-flash` … (if a model is rate-limited, out of quota, retired or doesn't answer within 14 s, DeskPilot switches to the next working model, says so in the feed, and saves the switch) | best available chat/vision model (e.g. `gpt-4o`) |
| Live voice | `gemini-4-live` → `gemini-3.8-live` → `gemini-3.1-flash-live-preview` → `gemini-2.5-flash-native-audio-preview-12-2025` | — (Live is Gemini-only) |
| Speech-to-text | `gemini-3.5-transcribe` | `whisper-1` |
| Text-to-speech | `gemini-3.8-flash-tts` | `gpt-4o-mini-tts` / `tts-1` |

**How the agent works:** one JSON step per reply — `{"thought", "actions": [...], "done", "message", "speak"}` — with coordinates on a 0–1000 grid mapped to the captured virtual desktop. Actions: `click` (with `button`: left/right/middle and `count`: 2), `move`, `drag`, `scroll`, `type`, `key`, `wait`, `done` — plus aliases like `right_click`, `double_click` and `middle_click`. Several actions run per step and a fresh screenshot is taken after each step. A prompt can batch up to five actions plus a settle wait into one model reply, so a task needs fewer round-trips. "Pause when I move the mouse" only watches while the agent is actually driving the mouse/keyboard.

## Staying in control

- **Stop button** on the Control page, or just say "stop" in voice mode.
- **Ctrl+Alt+Q** — global emergency hotkey that stops any running task and turns voice off.
- **Move the mouse** while the agent works and it pauses immediately — control is yours (can be turned off in Settings).
- Every screenshot the model sees is mirrored in the **Live view** card. The on-screen banner and click ripples are click-through and optional.
- DeskPilot clicks and types exactly like you would: avoid unattended tasks that confirm payments, delete files or change account security.

## API keys & privacy

- **Keys never touch this repo.** DeskPilot stores your settings in `%APPDATA%\DeskPilot\config.json`, outside the project folder, and `.gitignore` blocks `.env`, `config.json`, `*.key`, `*.pem` and secrets from ever being committed. The test suite uses only fake keys against local mock servers.
- **Encrypted at rest.** Your API key is encrypted with **Windows DPAPI** (tied to your Windows account) before it is written to disk — the plain key is never saved. The UI never shows a saved key, only that one is saved.
- **Nothing is hidden in the cloud.** The app only talks to the provider and base URL you configure (or your local Ollama / LM Studio server).
- Upgrading from the old **SkydiveAlt** name? On first run, settings (and DPAPI-encrypted keys) from `%APPDATA%\SkydiveAlt` are copied over automatically, leaving the old folder as a backup.

> **Contributing?** Never paste a real API key into an issue, screenshot, commit or test. Use the obviously fake `sk-test-…` style values from the tests. If you think a key leaked, revoke it with your provider immediately.

## Command line

```
DeskPilot.exe [--voice | --no-voice] [--page control|voice|settings|help] [--version] [--self-test]
```

- `--voice` — start the voice engine on launch.
- `--no-voice` — do not start the voice engine at launch.
- `--page …` — open a specific page first.
- `--self-test` — verify the bundled runtime (Qt, numpy, Pillow, requests, websockets, sounddevice + PortAudio) loads, then exit with code 0/1.

## Project layout

```
app/
  main.py          entry point (CLI flags, DPI awareness, single-instance lock, theme-matched title bar)
  config.py        settings, provider presets, DPAPI key encryption, SkydiveAlt migration
  llm.py           LLMClient: OpenAI-compatible + native Gemini REST, speech (STT/TTS), model resolution
  agent.py         the computer-use loop (screenshot → JSON step → actions → repeat)
  actions.py       action parsing/validation, coordinate grid mapping
  actuator.py      Win32 input: SendInput / SetCursorPos, smooth Bezier mouse, Unicode typing, wait, global hotkey
  vision.py        screenshot capture (all screens, DPI aware) → downscaled JPEG
  audio_io.py      microphone capture, PCM playback, clip playback, speech segmenter
  voice.py         LiveSession (Gemini Live WS), SilentVoice, VoiceManager (engine choice + automatic fallback)
  ui/              PySide6 GUI: main_window, widgets, theme (painted icons/logo), overlay, help_page
tests/
  mock_services.py local mock OpenAI-compatible + Gemini REST + Gemini Live WebSocket servers
  test_core.py     offline core tests (19 groups: config + DPAPI, client protocols, model fallback, voice engines, agent loop, actuator/vision, …)
  test_gui.py      offscreen GUI tests against the mocks (11 groups: pages, live/silent voice, theme switch, stale-lock recovery, task safety, API key never shown) + screenshot generator
tools/
  make_icon.py     renders assets/icon.ico + icon.png from the UI's vector mark
  build_exe.py     PyInstaller build → dist\DeskPilot.exe
assets/            icon.ico, icon.png
packaging/         Windows version info for the exe
docs/
  media/           the 100-second explainer film (1080p MP4), an animated GIF preview, the storyboard poster
  screenshots/     curated UI screenshots used in this README
```

## Run from source / rebuild / test

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# run from source
.\.venv\Scripts\python.exe -m app.main

# tests (local mock servers only; no real API keys or network needed)
.\.venv\Scripts\python.exe tests\test_core.py
.\.venv\Scripts\python.exe tests\test_gui.py
# on a headless/CI machine:
$env:QT_QPA_PLATFORM = "offscreen"; .\.venv\Scripts\python.exe tests\test_gui.py

# refresh the UI screenshots (writes to artifacts\shots)
.\.venv\Scripts\python.exe tests\test_gui.py --shots artifacts\shots

# rebuild the single-file exe + icon (PyInstaller onefile, windowed)
.\.venv\Scripts\python.exe tools\build_exe.py
```

Built and tested on Windows 11 with Python 3.14.

## Verification notes

- Core and GUI behaviour is verified against **local mock servers** that imitate the OpenAI-compatible, native Gemini REST and Gemini Live WebSocket protocols. **No real provider API key was used**, so live behaviour against real Gemini/OpenAI services (real model names, Live audio quality, real speech voices) has not been exercised here. If a provider's real API differs, model auto-picks can be overridden in Settings.
- `dist\DeskPilot.exe --self-test` passes in the frozen build.
- The UI screenshots in `docs/screenshots/` are rendered by the GUI test suite against the mock providers, so what you see is the real app styling — and no real key can appear in them.

## The film

The explainer in [`docs/media/`](docs/media/) is a 100-second, 1920×1080, 30 fps film (H.264 + AAC, 96 BPM original soundtrack) rendered entirely from code — every frame painted with PySide6 `QPainter` and piped to ffmpeg, the music synthesized in numpy and cue-locked to the scene cuts. The storyboard walks through one real-feeling workflow: ask → see → move → think → work → yours → control → close. In this repo: the 8 MB web MP4 (`docs/media/DeskPilot-Film-1080p.mp4`), a 4 MB animated GIF preview (`docs/media/film-preview.gif`) and the storyboard poster (`docs/media/film-poster.jpg`). The 18 MB high-bitrate cut and the `DeskPilot.exe` app live on the [v1.0.0 release](https://github.com/jawadCircuit/DeskPilot/releases/tag/v1.0.0). GitHub's file viewer doesn't stream video inline, so the README plays the GIF preview and links straight to the MP4 downloads.

## Requirements

- Windows 10 (2004+) or Windows 11, 64-bit.
- An internet connection to your chosen AI provider (or a local Ollama / LM Studio server).
- A microphone and speakers for voice; typed tasks work without them.

## License

[MIT](LICENSE) — free to use, modify and share. DeskPilot is an independent open-source project and is not affiliated with or endorsed by OpenAI.
