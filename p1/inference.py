from p1.clap import inference_clap
from p1.muq_large import inference_muq_large
from p1.mus2latent import inference_music2latent
from p1.stable_audio_similarity import inference_stable_audio_similarity
from p1.utils import *
import json
import os
from audiobox_aesthetics.infer import initialize_predictor
from Deep_MIR_hw2.Melody_acc import melody_accuracy


def run_all_inferences(target_dir, reference_dir, device='cuda'):
    results = {}

    print("Running Stable Audio Similarity Inference...")
    results['stable_audio_similarity'] = inference_stable_audio_similarity(target_dir, reference_dir, device=device)

    print("Running LAION-CLAP Inference...")
    results['clap'] = inference_clap(target_dir, reference_dir, device=device)

    print("Running MuQ-large Inference...")
    results['muq_large'] = inference_muq_large(target_dir, reference_dir, device=device)

    print("Running Music2Latent Inference...")
    results['music2latent'] = inference_music2latent(target_dir, reference_dir, device=device)

    return results

def evaluation(results, method_names=['stable_audio_similarity', 'clap', 'muq_large', 'music2latent']):
    # evaluate: calculate similarity by other metrics for top-1 retrieved results of each method 
    # (building a table, this can be done by precomputed similarity matrix)
    # row: methods, columns: other metrics, channel: different target audio
    evaluation_table = {}   # file-wise evaluation table
    audiobox = initialize_predictor()

    for (i, target_audio) in enumerate(results['target_files']):
        metric_dict = {}
        retrieved_audio_dict = {}
        retrieved_audio_quality = {}
        melody_acc_dict = {}
        # audiobox aesthetics (target audio)
        target_eval = audiobox.forward([{"path": target_audio}])[0]
        for j, method in enumerate(method_names):
            retrieved_index = results[method]['top_1_indice'][i]
            retrieved_audio = results['reference_files'][retrieved_index]
            retrieved_audio_dict[method] = retrieved_audio
            # compute other metrics between target_audio and retrieved_audio
            # e.g., chroma similarity, spectral contrast similarity, etc.
            metrics = [results[m]['similarity_matrix'][i][retrieved_index] for m in method_names]  # placeholder for other metrics
            metric_dict[method] = metrics
            # audiobox aesthetics (retrieved audio)
            retrieved_eval = audiobox.forward([{"path": retrieved_audio}])[0]
            retrieved_audio_quality[method] = retrieved_eval
            # melody accuracy
            melody_acc = melody_accuracy(target_audio, retrieved_audio)
            melody_acc_dict[method] = melody_acc

        evaluation_table[target_audio] = {
            'method': method_names,
            'retrieved_audio': retrieved_audio_dict,
            'metrics': metric_dict,
            'target_audio_quality': target_eval,
            'retrieved_audio_quality': retrieved_audio_quality,
            'melody_accuracy': melody_acc_dict,
        }
    return evaluation_table

if __name__ == "__main__":
    reference_dir = 'Deep_MIR_hw2/reference_music_list_60s'
    target_dir = 'Deep_MIR_hw2/target_music_list_60s'
    device = 'cuda:0'
    
    json_path = 'p1/results/all_inference_results.json'
    evaluation_results_path = 'p1/results/evaluation_results.json'
    if not os.path.exists(json_path):
        print(f"Running all inferences and saving to {json_path}...")
        all_results = run_all_inferences(target_dir, reference_dir, device=device)
        all_results['target_files'] = list_audio_files(target_dir)
        all_results['reference_files'] = list_audio_files(reference_dir)
        # Save results to a JSON file
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=4, ensure_ascii=False)
    else:
        print(f"Loading existing inference results from {json_path}...")
        with open(json_path, 'r', encoding='utf-8') as f:
            all_results = json.load(f)

    if not os.path.exists(evaluation_results_path):
        print(f"Running evaluation and saving to {evaluation_results_path}...")
        evaluation_results = evaluation(all_results)
        # Save evaluation results to a JSON file
        with open(evaluation_results_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=4, ensure_ascii=False)
    else:
        print(f"Loading existing evaluation results from {evaluation_results_path}...")
        with open(evaluation_results_path, 'r', encoding='utf-8') as f:
            evaluation_results = json.load(f)