import json
import os
import argparse
from p2.list_target_audio import list_audio_files

def _get_duration(path):
    try:
        import soundfile as sf
        info = sf.info(path)
        return float(info.frames) / float(info.samplerate)
    except Exception:
        # fallback if soundfile not available or file unreadable
        return 0.0

def build_inference_json(prompt, json_path, target_files):
    """
    Build a JSON file suitable for Audio Flamingo 3 inference.
    Each item follows the format shown in the README:
      {
        "id": "ID1",
        "sound": "path/to/file.wav",
        "duration": 1.23,
        "conversations": [
          {"from": "human", "value": "<sound>\nYour prompt here"}
        ]
      }
    Args:
      prompt: the textual prompt to attach to each audio (string).
      json_path: output json path (file or directory). If directory, file will be "inference.json".
      target_files: iterable of file paths to include.
    """
    metadata = []

    for i, filepath in enumerate(target_files):
        item = {
            "id": f"audio_{i}",
            "sound": os.path.abspath(filepath),
            "duration": _get_duration(filepath),
            "conversations": [
                {"from": "human", "value": "<sound>\n" + prompt}
            ],
        }
        metadata.append(item)

    # If json_path is a directory, write a default filename inside it
    out_path = json_path
    if os.path.isdir(json_path) or json_path.endswith(os.sep):
        os.makedirs(json_path, exist_ok=True)
        out_path = os.path.join(json_path, "inference.json")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return out_path


def _cli():
    p = argparse.ArgumentParser(description="Create AF3 inference JSON from audio files.")
    p.add_argument("prompt", default="describe the audio in detail, what instruments included, and describe the style, the speed, the loudness, the arrangement, and the feeling", help="Prompt text to attach to each audio (use without <sound>).")
    p.add_argument("out", help="Output json file path or directory.")
    p.add_argument("--audio-dir", "-d", help="Directory containing audio files to include.")
    p.add_argument("--files", "-f", nargs="*", help="Explicit list of audio file paths.")
    args = p.parse_args()

    if args.files:
        files = args.files
    elif args.audio_dir:
        files = list_audio_files(args.audio_dir)
    else:
        raise SystemExit("Provide --audio-dir or --files")

    out = build_inference_json(args.prompt, args.out, files)
    print("Wrote inference json to:", out)


if __name__ == "__main__":
    _cli()