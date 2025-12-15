import os
import subprocess
import tempfile
from pathlib import Path
import json
import re

# TRY IMPORTING WHISPER (Install with: pip install openai-whisper)
try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("Warning: 'openai-whisper' not installed. Audio fallback will not work.")

def format_timestamp(ts):
    """Convert VTT timestamp → HH:MM:SS (Existing function)"""
    h, m, s = 0, 0, 0
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        m, s = parts
    return f"{int(h):02d}:{int(m):02d}:{float(s):06.3f}"[:-3]

def format_seconds(seconds):
    """Convert seconds (float) to HH:MM:SS.mmm for consistency"""
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"[:-3]

def get_metadata(url):
    """(Existing function)"""
    cmd = ["yt-dlp", "--dump-json", "--no-playlist", url]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(result.stdout)
    d = info.get("upload_date", "N/A")
    date = f"{d[:4]}-{d[4:6]}-{d[6:]}" if d != "N/A" else "N/A"
    return {
        "title": info.get("title", "N/A"),
        "uploader": info.get("uploader", "N/A"),
        "upload_date": date,
        "url": url
    }

def get_vtt_subtitles(url, out_dir):
    """(Existing function)"""
    cmd = [
        "yt-dlp", "--write-auto-subs", "--write-subs", "--skip-download",
        "--sub-format", "vtt", "--output", os.path.join(out_dir, "%(id)s"), url
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    files = list(Path(out_dir).glob("*.vtt"))
    return files[0] if files else None

def parse_vtt(path):
    """(Existing function)"""
    captions = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if "-->" in line:
            start, end = line.split("-->")
            start = format_timestamp(start.strip())
            end = format_timestamp(end.strip())
            i += 1
            text_lines = []
            while i < len(lines) and lines[i].strip() != "":
                text_lines.append(lines[i].strip())
                i += 1
            text = " ".join(text_lines).strip()
            if text:
                captions.append({"start": start, "end": end, "text": text})
        i += 1
    return captions

# --- NEW FALLBACK FUNCTIONS ---

def download_audio(url, out_dir):
    """Download audio only (mp3/m4a) for transcription"""
    print("Downloading audio for transcription...")
    cmd = [
        "yt-dlp", "-x", "--audio-format", "mp3", 
        "--output", os.path.join(out_dir, "audio.%(ext)s"), 
        url
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    # Find the file (it might be audio.mp3)
    files = list(Path(out_dir).glob("audio.*"))
    return files[0] if files else None

def transcribe_audio_whisper(audio_path):
    """Transcribe audio using local Whisper model"""
    print("Loading Whisper model (this may take a moment)...")
    model = whisper.load_model("base") # 'base' is fast; use 'medium' for better accuracy
    print("Transcribing audio...")
    result = model.transcribe(str(audio_path))
    
    # Format Whisper segments to match VTT style used in your script
    captions = []
    for segment in result["segments"]:
        captions.append({
            "start": format_seconds(segment["start"]),
            "end": format_seconds(segment["end"]),
            "text": segment["text"].strip()
        })
    return captions

# --- MAIN ---

def main():
    url = input("Enter YouTube URL: ").strip()
    print("Fetching metadata...")
    try:
        metadata = get_metadata(url)
    except Exception as e:
        print(f"Error fetching metadata: {e}")
        return

    captions = []

    with tempfile.TemporaryDirectory() as tmp:
        print("Checking for subtitles...")
        vtt_path = get_vtt_subtitles(url, tmp)

        if vtt_path:
            print("Subtitles found. Parsing...")
            captions = parse_vtt(vtt_path)
        else:
            print("No subtitles found.")
            if WHISPER_AVAILABLE:
                print("Falling back to Whisper AI transcription...")
                audio_path = download_audio(url, tmp)
                if audio_path:
                    captions = transcribe_audio_whisper(audio_path)
                else:
                    print("Error: Could not download audio.")
                    return
            else:
                print("Whisper is not installed. Cannot transcribe. Install with 'pip install openai-whisper'.")
                return

    # Save outputs (Same as before)
    if captions:
        txt_lines = [f"[{c['start']} → {c['end']}] {c['text']}" for c in captions]
        with open("transcript.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(txt_lines))

        with open("transcript.json", "w", encoding="utf-8") as f:
            json.dump({"metadata": metadata, "captions": captions}, f, indent=4)

        print(f"Done! Saved {len(captions)} segments to transcript.txt + transcript.json")
    else:
        print("Failed to generate transcript.")

if __name__ == "__main__":
    main()