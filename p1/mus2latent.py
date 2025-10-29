import os
import numpy as np
import librosa
import matplotlib.pyplot as plt
import torch
from torch.nn import CosineSimilarity
from music2latent import EncoderDecoder
from tqdm import tqdm
from p1.utils import *

def get_latent(filelist, sr=44100, encdec=None, device='cuda'):
    latents = []
    if encdec is None:
        encdec = EncoderDecoder()
        encdec.to(device).eval()

    for f in tqdm(filelist):
        wv, sr = librosa.load(f, sr=44100)

        latent = torch.mean(encdec.encode(wv).squeeze(0), dim=1)   # (1, channel, time_axis) -> (channel)
        latents.append(latent)

    return torch.stack(latents, dim=0)  # (N, latent_dim)

def inference_music2latent(target_dir, reference_dir, device='cuda:0'):
    print("Retrieving using Music2Latent...")
    encdec = EncoderDecoder()

    reference_audio_file = list_audio_files(reference_dir)
    target_audio_file = list_audio_files(target_dir)

    reference_latents = get_latent(reference_audio_file, encdec=encdec, device=device)
    target_latents = get_latent(target_audio_file, encdec=encdec, device=device)

    similarity_matrix = get_similarity_matrix(target_latents, reference_latents)
    
    top_1_value, top_1_indice = get_top_k_similar(similarity_matrix, k=1)
    top_1_value, top_1_indice = top_1_value.squeeze(1), top_1_indice.squeeze(1) # squeeze to (n_targets,)

    # clear model from GPU
    del encdec
    torch.cuda.empty_cache()

    return {
        "top_1_value": top_1_value.cpu().tolist(),
        "top_1_indice": top_1_indice.cpu().tolist(),
        "similarity_matrix": similarity_matrix.cpu().tolist()
    }

if __name__ == "__main__":
    reference_audio_file = list_audio_files('Deep_MIR_hw2/reference_music_list_60s')
    target_audio_file = list_audio_files('Deep_MIR_hw2/target_music_list_60s')

    reference_latents = get_latent(reference_audio_file)
    target_latents = get_latent(target_audio_file)

    similarity_matrix = get_similarity_matrix(target_latents, reference_latents)
    print("Similarity matrix shape:", similarity_matrix.shape)  # (92, 9)
    print("Similarity matrix:", similarity_matrix)  # (92, 9)

    max_test_length = 20
    plot_similarity_matrix(similarity_matrix, 
                        x_labels=[os.path.basename(f)[:max_test_length].replace('.wav', '') for f in reference_audio_file],
                        y_labels=[os.path.basename(f)[:max_test_length].replace('.wav', '') for f in target_audio_file],
                        save_path='p1/results/music2latent/similarity_matrix.png')

    # Get top-3 similar audios for each target audio
    k = 3
    top_k_values, top_k_indices = get_top_k_similar(similarity_matrix, k=k)
    with open(f'p1/results/music2latent/top_{k}_similar_audios.txt', 'w') as f:
        for top_k_val, top_k_idx, target_file in zip(top_k_values, top_k_indices, target_audio_file):
            print(f"Target audio: {target_file}")
            f.write(f"Target audio: {target_file}\n")
            for val, idx in zip(top_k_val, top_k_idx):
                print(f"  Similar audio: {reference_audio_file[idx]}, Similarity: {val.item():.4f}")
                f.write(f"  Similar audio: {reference_audio_file[idx]}, Similarity: {val.item():.4f}\n")
