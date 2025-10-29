import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch.nn import CosineSimilarity
import json


# list audio files in a directory
def list_audio_files(dir):
    return [os.path.join(dir, file) for file in sorted(os.listdir(dir)) if file.endswith('.wav') or file.endswith('.mp3')]

def get_similarity(a_embed, b_embed):
    cos = CosineSimilarity(dim=0, eps=1e-6)
    return cos(a_embed, b_embed)

def get_similarity_matrix(a_embeds, b_embeds):
    sims = [[get_similarity(a_embed=a_embed, b_embed=b_embed) for b_embed in b_embeds] for a_embed in a_embeds]
    return torch.tensor(sims)

def plot_similarity_matrix(similarity_matrix, x_labels, y_labels, save_path='similarity_matrix.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.figure(figsize=(20, 12))
    plt.imshow(similarity_matrix, cmap='viridis', aspect='auto')
    plt.colorbar(label='Cosine Similarity')
    plt.xticks(ticks=np.arange(len(x_labels)), labels=x_labels, rotation=90, fontsize=12)
    plt.yticks(ticks=np.arange(len(y_labels)), labels=y_labels, fontsize=12)
    plt.xlabel('Reference Audio Files')
    plt.ylabel('Target Audio Files')
    plt.title('Audio Similarity Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def get_top_k_similar(similarity_matrix, k=5):
    top_k_values, top_k_indices = torch.topk(similarity_matrix, k=k, dim=1)
    return top_k_values, top_k_indices

def make_reports(results, method_names, filenames, save_path='evaluation_report.json'):
    # results: dict of method_name -> (top_k_values, top_k_indices, target_audio_file, reference_audio_file, similarity_matrix)
    report = {}
    for method_name in method_names:
        top_k_values, top_k_indices, target_audio_file, reference_audio_file, similarity_matrix = results[method_name]
        method_report = {}
        for i, target_file in enumerate(target_audio_file):
            target_basename = os.path.basename(target_file)
            method_report[target_basename] = []
            for j in range(top_k_indices.size(1)):
                ref_index = top_k_indices[i, j].item()
                ref_file = reference_audio_file[ref_index]
                ref_basename = os.path.basename(ref_file)
                sim_value = top_k_values[i, j].item()
                method_report[target_basename].append({
                    'reference_file': ref_basename,
                    'similarity': sim_value
                })
        report[method_name] = method_report