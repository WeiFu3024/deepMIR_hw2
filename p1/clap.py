import os
import numpy as np
import librosa
import torch
from torch.nn import CosineSimilarity
import laion_clap
from p1.utils import *

def inference_clap(target_dir, reference_dir, device='cuda:1'):
    torch.cuda.set_device(device)
    print("Retrieving using LAION-CLAP...")
    model = laion_clap.CLAP_Module(enable_fusion=False)
    model.load_ckpt() # download the default pretrained checkpoint.
    model.to(device)

    target_audio_file = list_audio_files(target_dir)
    reference_audio_file = list_audio_files(reference_dir)
    
    reference_embeddings = model.get_audio_embedding_from_filelist(reference_audio_file, use_tensor=True)
    target_embeddings = model.get_audio_embedding_from_filelist(target_audio_file, use_tensor=True)
    
    similarity_matrix = get_similarity_matrix(target_embeddings, reference_embeddings)
    
    top_1_value, top_1_indice = get_top_k_similar(similarity_matrix, k=1)   # dim (n_targets, 1)
    top_1_value, top_1_indice = top_1_value.squeeze(1), top_1_indice.squeeze(1) # squeeze to (n_targets,)
    
    # clear model from GPU
    del model
    torch.cuda.empty_cache()

    return {
        "top_1_value": top_1_value.cpu().tolist(),
        "top_1_indice": top_1_indice.cpu().tolist(),
        "similarity_matrix": similarity_matrix.cpu().tolist()
    }

if __name__ == "__main__":
    device = 'cuda:1'
    print(torch.cuda.get_device_name(0))
    # torch.cuda.set_device(device)
    model = laion_clap.CLAP_Module(enable_fusion=False)
    model.load_ckpt() # download the default pretrained checkpoint.
    model.to('cuda')

    # Directly get audio embeddings from audio files

    reference_audio_file = list_audio_files('Deep_MIR_hw2/reference_music_list_60s')
    target_audio_file = list_audio_files('Deep_MIR_hw2/target_music_list_60s')

    reference_embeddings = model.get_audio_embedding_from_filelist(reference_audio_file, use_tensor=True)
    print("Reference audio embeddings shape:", reference_embeddings.shape)  # (92, 512)

    target_embeddings = model.get_audio_embedding_from_filelist(target_audio_file, use_tensor=True)
    print("Target audio embeddings shape:", target_embeddings.shape)    # (9, 512)

    similarity_matrix = get_similarity_matrix(target_embeddings, reference_embeddings)
    print("Similarity matrix shape:", similarity_matrix.shape)  # (92, 9)
    print("Similarity matrix:", similarity_matrix)  # (92, 9)

    # Get top-3 similar audios for each target audio
    k = 3
    top_k_values, top_k_indices = get_top_k_similar(similarity_matrix, k=k)
    with open(f'p1/results/clap/top_{k}_similar_audios.txt', 'w') as f:
        for top_k_val, top_k_idx, target_file in zip(top_k_values, top_k_indices, target_audio_file):
            print(f"Target audio: {target_file}")
            f.write(f"Target audio: {target_file}\n")
            for val, idx in zip(top_k_val, top_k_idx):
                print(f"  Similar audio: {reference_audio_file[idx]}, Similarity: {val.item():.4f}")
                f.write(f"  Similar audio: {reference_audio_file[idx]}, Similarity: {val.item():.4f}\n")

    max_test_length = 20
    plot_similarity_matrix(similarity_matrix, 
                        x_labels=[os.path.basename(f)[:max_test_length].replace('.wav', '') for f in reference_audio_file],
                        y_labels=[os.path.basename(f)[:max_test_length].replace('.wav', '') for f in target_audio_file],
                        save_path='p1/results/clap/similarity_matrix.png')