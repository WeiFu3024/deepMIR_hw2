import os
import subprocess
from tqdm import tqdm
from p2.list_target_audio import list_audio_files 

def inference_json(prompt, target_files, store_path="p2/audio-flamingo3/test.txt"):
    working_dir = "audio-flamingo"

    env = os.environ.copy()
    env['PYTHONPATH'] = f"{working_dir}:{env.get('PYTHONPATH', '')}"

    for filepath in tqdm(target_files):
        print(f"--- Running inference for: {filepath} ---")
        
        subprocess.run([
            "python", 
            "llava/cli/infer_audio.py",
            "--model-base", "nvidia/audio-flamingo-3",
            "--text", prompt,
            "--media", os.path.join("..", filepath),
            "--think-mode",
            "--store-path", os.path.join("..", store_path)
        ], 
        cwd=working_dir,
        env=env,
        check=True)


if __name__ == "__main__":
    prompt = "describe the audio in detail, what instruments included, and describe the style, the speed, the loudness, the arrangement, and the feeling"
    target_dir = "Deep_MIR_hw2/reference_music_list_60s" 
    target_files = list_audio_files(target_dir)
    store_path = "p2/audio-flamingo3/prompt_ref.txt"

    os.makedirs(os.path.dirname(store_path), exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as f:
        f.write(f'# Prompt\n{prompt}\n\n')

    inference_json(prompt, target_files, store_path=store_path)
    print("\nInference script finished.")
