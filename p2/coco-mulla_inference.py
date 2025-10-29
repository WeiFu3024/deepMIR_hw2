import os
import subprocess
import gdown
from p2.list_target_audio import list_audio_files
from p2.read_condition import get_prompts
from p2.chord_progression import extract_chord_progression


DRIVE_ID = "1G4XGR7LJmB3sFPZorRwKz-omDbI5K1T2"
CHECKPOINT_PATH = "checkpoints/coco_mulla.pth"


def get_checkpoint():
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    gdown.download(id=DRIVE_ID, output=CHECKPOINT_PATH, quiet=False)

def coco_mulla_inference(target_dir, output_dir, midi_dir, chord_dir, prompt_path, device='cuda:2'):
    # example command to run the inference script
    # python inference.py --num_layers=48 --latent_dim=12 \
    #                 --output_folder=your_output_folder \
    #                 --model_path=your_model_weight_path \
    #                 --audio_path=your_audio_path \
    #                 --midi_path=your_midi_path \
    #                 --chord_path=your_chord_path \
    #                 --prompt_path=your_prompt_path \
    #                 --onset=your_onset  
    working_dir = "coco-mulla-repo"
    env = os.environ.copy()
    env['PYTHONPATH'] = f"{working_dir}:{env.get('PYTHONPATH', '')}"
    env['CUDA_VISIBLE_DEVICES'] = device.split(':')[-1]  # set the correct GPU device

    if not os.path.exists(CHECKPOINT_PATH):
        get_checkpoint()
    temp_prompt_path = os.path.join(os.path.dirname(prompt_path), f"temp_prompt.txt")
    
    midi_files = [os.path.join(midi_dir, f) for f in sorted(os.listdir(midi_dir)) if f.endswith('.mid')]

    if not os.path.exists(chord_dir) or len(os.listdir(chord_dir)) == 0:
        extract_chord_progression(list_audio_files(target_dir), chord_dir, device=device)
    chord_files = [os.path.join(chord_dir, f) for f in sorted(os.listdir(chord_dir)) if f.endswith('.json')]

    for (i, audio_file) in enumerate(list_audio_files(target_dir)):
        filename = os.path.basename(audio_file).replace('.wav', '')
        midi_path = midi_files[i]
        chord_path = chord_files[i]
        prompt = get_prompts(prompt_path)[1][i]
        
        # make temp prompt file
        with open(temp_prompt_path, 'w') as f:
            f.write(prompt)

        command = [
            "python", "inference.py",
            "--num_layers=48", "--latent_dim=12",
            f"--output_folder={os.path.join('..', output_dir)}",
            f"--audio_path={os.path.join('..', audio_file)}",
            f"--midi_path={os.path.join('..', midi_path)}",
            f"--chord_path={os.path.join('..', chord_path)}",
            f"--prompt_path={os.path.join('..', temp_prompt_path)}",
            f"--model_path={os.path.join('..', CHECKPOINT_PATH)}",
            f"--offset=0",
            f"--prefix=test_{i}"
        ]

        subprocess.run(command, cwd=working_dir, env=env, check=True)
    
    os.remove(temp_prompt_path)
        

if __name__ == "__main__":
    target_dir = "Deep_MIR_hw2/target_music_list_60s"
    output_dir = "p2/coco_mulla_outputs"
    midi_dir = "p2/basic_pitch_outputs"
    chord_dir = "p2/chord_progression_outputs"
    prompt_path = "p2/audio-flamingo3/prompt.txt"
    coco_mulla_inference(target_dir, output_dir, midi_dir, chord_dir, prompt_path, device='cuda:1')