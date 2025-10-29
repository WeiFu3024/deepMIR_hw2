import os
import subprocess
from p2.list_target_audio import list_audio_files
from p2.read_condition import get_prompts

def inference_muscontrollite(audio_files, prompts, condition_type, output_dir, gpu_id):
    working_dir = "MuseControlLite"

    env = os.environ.copy()
    env['PYTHONPATH'] = f"{working_dir}:{env.get('PYTHONPATH', '')}"
    env['CUDA_VISIBLE_DEVICES'] = gpu_id
    
    command = [
        "python", "MuseControlLite_inference.py",
    ]
    command.extend(["--audio_files"] + [os.path.join("..", af) for af in audio_files])
    command.extend(["--text_prompts"] + prompts)
    command.extend(["--condition_type"] + condition_type)
    command.extend(["--output_dir", os.path.join("..", output_dir)])
    command.extend(["--gpu_id", gpu_id])

    print("Running command:", ' '.join(command))

    subprocess.run(
        command,
        cwd=working_dir,
        env=env,
        check=True
    )

if __name__ == "__main__":
    target_files = list_audio_files('Deep_MIR_hw2/target_music_list_60s')
    files, prompts = get_prompts('p2/audio-flamingo3/prompt.txt')
    assert files == target_files, f"Mismatch between listed audio files and prompt files. \n{files} \nvs \n{target_files}"
    condition_type = ["melody_mono"]
    output_dir = "p2/muscontrollite_melody_only_outputs"
    gpu_id = "1"

    inference_muscontrollite(target_files, prompts, condition_type, output_dir, gpu_id)