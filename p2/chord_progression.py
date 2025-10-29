import os
import subprocess
from p2.list_target_audio import list_audio_files

def extract_chord_progression(audio_paths, output_dir, device='cuda'):
    os.makedirs(output_dir, exist_ok=True)
    working_dir = "coco-mulla-repo/ISMIR2019-Large-Vocabulary-Chord-Recognition"
    env = os.environ.copy()
    env['PYTHONPATH'] = f"{working_dir}:{env.get('PYTHONPATH', '')}"
    env['CUDA_VISIBLE_DEVICES'] = device.split(':')[-1]  # set the correct GPU device
    
    for audio_path in audio_paths:
        # python3 chord_recognition.py path_to_audio_file path_to_output_file [chord_dict]
        
        command = [
            "python3", "chord_recognition.py",
            os.path.join("../..", audio_path),
            os.path.join("../..", output_dir, f"{os.path.basename(audio_path).replace('.wav', '')}.json")
        ]
        subprocess.run(command, cwd=working_dir, env=env, check=True)
        

if __name__ == "__main__":
    device="cuda:2"
    target_dir = "Deep_MIR_hw2/target_music_list_60s"
    output_dir = "p2/chord_progression_outputs"
    audio_paths = list_audio_files(target_dir)
    extract_chord_progression(audio_paths, output_dir, device=device)