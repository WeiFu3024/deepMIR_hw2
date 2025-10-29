from p1.utils import *
from p1.clap import inference_clap
from p1.muq_large import inference_muq_large
from p1.mus2latent import inference_music2latent
from p1.stable_audio_similarity import inference_stable_audio_similarity
from torch.nn import CosineSimilarity
import json
import os
from audiobox_aesthetics.infer import initialize_predictor
from Deep_MIR_hw2.Melody_acc import melody_accuracy
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm

def evaluation_full_datas(target_dir, reference_dir, device='cuda'):
    """
    For each (target, reference) pair, calculate similarities of 4 methods, delta quality metrics, and melody accuracy
    and save the results in a JSON file.
    """
    
    results = {}    # filepair-wise results

    target_audio_files = list_audio_files(target_dir)   # row files
    reference_audio_files = list_audio_files(reference_dir) # column files

    # stable audio similarity
    print("Computing Stable Audio Similarity embeddings...")
    _, _, stable_audio_similarity_matrix = inference_stable_audio_similarity(target_dir, reference_dir, device=device).values()
    # clap
    print("Computing CLAP embeddings...")
    _, _, clap_similarity_matrix = inference_clap(target_dir, reference_dir, device=device).values()
    # muq large
    print("Computing MuQ-large embeddings...")
    _, _, muq_large_similarity_matrix = inference_muq_large(target_dir, reference_dir, device=device).values()
    # music2latent
    print("Computing Music2Latent embeddings...")
    _, _, music2latent_similarity_matrix = inference_music2latent(target_dir, reference_dir, device=device).values()

    # initialize audiobox predictor
    audiobox = initialize_predictor()

    # quality
    batch_size = 16
    target_qualitys = []
    reference_qualitys = []
    for i in tqdm(range(0, len(target_audio_files), batch_size)):
        target_qualitys.extend(audiobox.forward([{"path": f} for f in target_audio_files[i:i+batch_size]]))
    for i in tqdm(range(0, len(reference_audio_files), batch_size)):
        reference_qualitys.extend(audiobox.forward([{"path": f} for f in reference_audio_files[i:i+batch_size]]))
    # handle last batch if not full
    if len(target_audio_files) % batch_size != 0:
        target_qualitys.extend(audiobox.forward([{"path": f} for f in target_audio_files[len(target_audio_files) - len(target_audio_files) % batch_size:]]))
    if len(reference_audio_files) % batch_size != 0:
        reference_qualitys.extend(audiobox.forward([{"path": f} for f in reference_audio_files[len(reference_audio_files) - len(reference_audio_files) % batch_size:]]))

    # file-pair wise evaluation
    for i, target_file in enumerate(target_audio_files):
        for j, reference_file in enumerate(reference_audio_files):
            # retrieve similarities
            stable_audio_similarity = stable_audio_similarity_matrix[i][j]
            clap_similarity = clap_similarity_matrix[i][j]
            muq_large_similarity = muq_large_similarity_matrix[i][j]
            music2latent_similarity = music2latent_similarity_matrix[i][j]

            # audiobox aesthetics
            delta_quality = {k: reference_qualitys[j][k] - target_qualitys[i][k] for k in target_qualitys[i].keys()}

            # melody accuracy
            melody_acc = melody_accuracy(target_file, reference_file)

            results[f'{target_file}, {reference_file}'] = {
                "stable_audio_similarity": stable_audio_similarity,
                "clap_similarity": clap_similarity,
                "muq_large_similarity": muq_large_similarity,
                "music2latent_similarity": music2latent_similarity,
                "delta_CE": delta_quality["CE"],
                "delta_CU": delta_quality["CU"],
                "delta_PC": delta_quality["PC"],
                "delta_PQ": delta_quality["PQ"],
                "melody_accuracy": melody_acc
            }

    # save results
    save_path = 'p1/results/evaluation_full_datas.json'
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    return results

def correlation_matrix(results, save_path='p1/results/correlation_matrix_full_datas.png'):
    """
    Compute Pearson correlations between the retrieved similarity values of different methods,
    delta quality metrics, and melody accuracy, and plot the correlation matrix.
    """

    # Prepare data for correlation analysis
    data = {
        "stable_audio_similarity": [],
        "clap_similarity": [],
        "muq_large_similarity": [],
        "music2latent_similarity": [],
        "delta_CE": [],
        "delta_CU": [],
        "delta_PC": [],
        "delta_PQ": [],
        "melody_accuracy": []
    }

    for key, value in results.items():
        data["stable_audio_similarity"].append(value["stable_audio_similarity"])
        data["clap_similarity"].append(value["clap_similarity"])
        data["muq_large_similarity"].append(value["muq_large_similarity"])
        data["music2latent_similarity"].append(value["music2latent_similarity"])
        data["delta_CE"].append(value["delta_CE"])
        data["delta_CU"].append(value["delta_CU"])
        data["delta_PC"].append(value["delta_PC"])
        data["delta_PQ"].append(value["delta_PQ"])
        data["melody_accuracy"].append(value["melody_accuracy"])

    print("Computing correlation matrix...")
    df = pd.DataFrame(data)
    corr = df.corr()

    # Plot correlation matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, center=0, square=True)
    plt.title('Correlation Matrix of Evaluation Metrics')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Correlation matrix saved to {save_path}")


if __name__ == "__main__":
    target_dir = 'Deep_MIR_hw2/target_music_list_60s'
    reference_dir = 'Deep_MIR_hw2/reference_music_list_60s'
    device = 'cuda:0'

    if not os.path.exists('p1/results/evaluation_full_datas.json'):
        results = evaluation_full_datas(target_dir, reference_dir, device=device)
    else:
        with open('p1/results/evaluation_full_datas.json', 'r', encoding='utf-8') as f:
            results = json.load(f)
    correlation_matrix(results, save_path='p1/results/correlation_matrix_full_datas.png')