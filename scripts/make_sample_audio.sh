#!/usr/bin/env bash
# Generates datasets/samples/sample_meeting_audio.wav with the macOS built-in `say` voice.
# No audio is bundled because this repository's build environment had no offline TTS engine.
set -euo pipefail
cd "$(dirname "$0")/.."
TEXT="The NeuroRoute demonstration meeting is scheduled for Monday at ten thirty in the morning. The meeting room is Delta 204."
OUT="datasets/samples/sample_meeting_audio.wav"
if command -v say >/dev/null 2>&1 && command -v afconvert >/dev/null 2>&1; then
  say -o /tmp/nr_meeting.aiff "$TEXT"
  afconvert -f WAVE -d LEI16@16000 /tmp/nr_meeting.aiff "$OUT"
  rm -f /tmp/nr_meeting.aiff
elif command -v espeak-ng >/dev/null 2>&1; then
  espeak-ng -w "$OUT" "$TEXT"
elif command -v espeak >/dev/null 2>&1; then
  espeak -w "$OUT" "$TEXT"
else
  echo "No TTS engine found (macOS 'say' or espeak-ng). Record the sentence yourself as a WAV:" >&2
  echo "  $TEXT" >&2
  exit 1
fi
echo "Created $OUT"
