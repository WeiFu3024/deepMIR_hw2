import os
import torch, torchaudio
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write
from p2.read_condition import get_prompts
from p2.list_target_audio import list_audio_files

def load_audios(filelist, device='cuda'):
    audios = []
    sr = None
    for filepath in filelist:
        audio, sr_t = torchaudio.load(filepath)
        audio = audio.to(device)
        audios.append(audio)
        if sr is not None:
            assert sr == sr_t, "All audio files must have the same sample rate"
        else:
            sr = sr_t

    return torch.stack(audios), sr

def generate_and_save(model, prompt_path, target_dir, output_dir, duration=60, melody_conditioning=True):

    os.makedirs(output_dir, exist_ok=True)
    target_files = list_audio_files(target_dir)
    melodies, sr = load_audios(target_files)
    prompts = get_prompts(prompt_path)[1]

    model.set_generation_params(duration=duration)  # generate 60 seconds.
    
    # generates using the melody from the given audio and the provided descriptions.
    if melody_conditioning:
        wavs = model.generate_with_chroma(prompts, melodies, sr)
    else:
        wavs = model.generate(prompts)

    for i, wav in enumerate(wavs):
        length = min(wav.shape[-1], melodies[i].shape[-1])
        output_path = os.path.join(output_dir, f"test_{i}")
        audio_write(output_path, wav[:length].cpu(), sr, strategy="loudness")
        audio_write(os.path.join(output_dir, f"original_{i}"), melodies[i][:length].cpu(), sr, strategy="loudness")


if __name__ == "__main__":
    # setup environment
    device = "cuda:0"
    
    target_dir = "Deep_MIR_hw2/target_music_list_60s"
    w_cond_generated_dir = "p2/musicgen_outputs"
    wo_cond_generated_dir = "p2/musicgen_outputs_wo_cond"
    prompt_path = "p2/audio-flamingo3/prompt.txt"

    model = MusicGen.get_pretrained('facebook/musicgen-melody')

    # generate with melody conditioning
    generate_and_save(model, prompt_path, target_dir=target_dir, output_dir=w_cond_generated_dir, duration=60)
    # generate without melody conditioning
    generate_and_save(model, prompt_path, target_dir=target_dir, output_dir=wo_cond_generated_dir, duration=60, melody_conditioning=False)