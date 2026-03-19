#!/usr/bin/env python3
"""
Local Video/Audio Transcriptor
Scans a folder for video/audio files and transcribes them via OpenAI Whisper API.
"""

import os
import re
import subprocess
import sys

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "transcripts")
os.makedirs(OUTPUT_DIR, exist_ok=True)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".wmv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
ALL_EXTENSIONS = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS


def scan_folder(folder):
    files = []
    for f in sorted(os.listdir(folder)):
        ext = os.path.splitext(f)[1].lower()
        if ext in ALL_EXTENSIONS:
            files.append(os.path.join(folder, f))
    return files


def extract_audio(input_path, output_path):
    """Extract audio from a local video/audio file using ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-vn", "-acodec", "libmp3lame", "-ab", "64k", "-ar", "16000",
        output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return result.returncode == 0 and os.path.exists(output_path)


def transcribe_whisper_api(audio_path):
    """Transcribe audio via OpenAI Whisper API."""
    size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    if size_mb > 24:
        print(f"    Audio too large ({size_mb:.1f} MB) — splitting into chunks...")
        return transcribe_large_file(audio_path)

    result = subprocess.run(
        ["curl", "-s", "https://api.openai.com/v1/audio/transcriptions",
         "-H", f"Authorization: Bearer {OPENAI_API_KEY}",
         "-F", f"file=@{audio_path}",
         "-F", "model=whisper-1",
         "-F", "response_format=text"],
        capture_output=True, text=True, timeout=120
    )
    if result.returncode == 0 and result.stdout and "error" not in result.stdout.lower()[:20]:
        return result.stdout.strip()
    return None


def transcribe_large_file(audio_path):
    """Split large audio into 10-minute chunks and transcribe each."""
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "csv=p=0", audio_path],
        capture_output=True, text=True
    )
    duration = float(probe.stdout.strip()) if probe.stdout.strip() else 0
    if duration <= 0:
        return None

    chunk_duration = 600
    chunks = int(duration / chunk_duration) + 1
    full_transcript = []

    for i in range(chunks):
        start = i * chunk_duration
        chunk_path = f"{audio_path}.chunk{i}.mp3"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", str(start), "-t", str(chunk_duration),
             "-i", audio_path, "-acodec", "libmp3lame", "-ab", "64k",
             "-ar", "16000", chunk_path],
            capture_output=True, timeout=120
        )
        if os.path.exists(chunk_path):
            print(f"    Transcribing chunk {i+1}/{chunks}...")
            text = transcribe_whisper_api(chunk_path)
            if text:
                full_transcript.append(text)
            os.remove(chunk_path)

    return " ".join(full_transcript) if full_transcript else None


def safe_filename(name):
    return re.sub(r'[^\w\s-]', '', name)[:60].strip().replace(' ', '_')


def transcribe_file(filepath):
    basename = os.path.splitext(os.path.basename(filepath))[0]
    fname = safe_filename(basename)
    ext = os.path.splitext(filepath)[1].lower()

    audio_path = os.path.join(OUTPUT_DIR, f"{fname}_audio.mp3")

    if ext in AUDIO_EXTENSIONS:
        # Already audio — convert/normalize with ffmpeg
        print(f"    Normalizing audio...")
    else:
        print(f"    Extracting audio...")

    if not extract_audio(filepath, audio_path):
        print(f"    Failed to extract audio from {filepath}")
        return None

    size_mb = os.path.getsize(audio_path) / (1024 * 1024)
    print(f"    Audio: {size_mb:.1f} MB — Transcribing...")

    transcript = transcribe_whisper_api(audio_path)
    os.remove(audio_path)

    if not transcript:
        print("    Transcription failed. Is OPENAI_API_KEY set?")
        return None

    outpath = os.path.join(OUTPUT_DIR, f"{fname}.txt")
    with open(outpath, 'w') as f:
        f.write(f"# {basename}\n")
        f.write(f"# Source: {filepath}\n\n")
        f.write(transcript)

    print(f"    -> Saved: {outpath}")
    return outpath


def main():
    if subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0:
        print("[!] ffmpeg not found. Install: sudo apt install ffmpeg")
        sys.exit(1)

    if not OPENAI_API_KEY:
        print("[!] Warning: OPENAI_API_KEY not set. Transcription won't work.")
        print("    Set it: export OPENAI_API_KEY=sk-...\n")

    # Get folder from argument or prompt
    if len(sys.argv) > 1:
        folder = sys.argv[1]
    else:
        folder = input("Enter folder path with videos: ").strip()

    folder = os.path.expanduser(folder)
    if not os.path.isdir(folder):
        print(f"[!] Not a valid folder: {folder}")
        sys.exit(1)

    files = scan_folder(folder)
    if not files:
        print(f"[!] No video/audio files found in: {folder}")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Found {len(files)} file(s) in: {folder}")
    print(f"{'='*60}\n")
    for i, f in enumerate(files):
        print(f"  {i+1:3d}. {os.path.basename(f)}")

    print(f"\nPick a file number (or 'all', or range like '1-3'):")
    choice = input("> ").strip()

    if choice.lower() == 'all':
        selected = files
    elif '-' in choice:
        s, e = choice.split('-')
        selected = files[int(s)-1:int(e)]
    else:
        try:
            selected = [files[int(choice) - 1]]
        except (ValueError, IndexError):
            print("Invalid choice")
            sys.exit(1)

    print()
    for filepath in selected:
        print(f"{'─'*60}")
        print(f"  {os.path.basename(filepath)}")
        transcribe_file(filepath)

    print(f"\n{'='*60}")
    print(f"  Done! Transcripts saved to: {OUTPUT_DIR}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
