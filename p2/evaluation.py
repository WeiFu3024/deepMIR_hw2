import torch
import os, sys
from p2.list_target_audio import list_audio_files
from p2.read_condition import get_prompts
from Deep_MIR_hw2.Melody_acc import melody_accuracy
import laion_clap
from muq import MuQ
from p1.mus2latent import get_latent as music2latent_get_latent
from p1.muq_large import get_latent as muq_large_get_latent
from p1.stable_audio_similarity import batch_encode
from diffusers import StableAudioPipeline
from torch.nn import CosineSimilarity
from audiobox_aesthetics.infer import initialize_predictor
from matplotlib import pyplot as plt
import numpy as np
import json


def get_cosine_similarity(target_embeddings, generated_embeddings):
    assert target_embeddings.shape[1] == generated_embeddings.shape[1], "Embedding dimensions must match."
    cos = CosineSimilarity(dim=1, eps=1e-6)
    return cos(target_embeddings, generated_embeddings)

def plot_audiobox_results(results, filenames, save_path='p2/results/audiobox_aesthetics/audiobox_results.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # results: list of dict, each dict has 'CE', 'CU', 'PC', 'PQ' keys
    # filenames: list of file names corresponding to results
    ce_scores = [res['CE'] for res in results] + [np.mean([res['CE'] for res in results])]
    cu_scores = [res['CU'] for res in results] + [np.mean([res['CU'] for res in results])]
    pc_scores = [res['PC'] for res in results] + [np.mean([res['PC'] for res in results])]
    pq_scores = [res['PQ'] for res in results] + [np.mean([res['PQ'] for res in results])]

    # make grouped bar plot
    plt.figure(figsize=(12, 8))
    x = range(len(filenames) + 1)   # +1 for average
    width = 0.2  # width of each bar

    plt.bar([i - 1.5 * width for i in x], ce_scores, width, label='CE')
    plt.bar([i - 0.5 * width for i in x], cu_scores, width, label='CU')
    plt.bar([i + 0.5 * width for i in x], pc_scores, width, label='PC')
    plt.bar([i + 1.5 * width for i in x], pq_scores, width, label='PQ')

    plt.xticks(x, [f'File {i+1}' for i in x[:-1]] + ['average'], rotation=45)
    plt.xlabel('Audio Files')
    plt.ylabel('Scores')
    plt.title('Audiobox Aesthetics Scores')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)

def make_reports(result_dirs, method_names, filenames, prefixes, postfixes, save_path='p2/results/evaluation_report.json'):
    # make report for different result dirs
    reports = {}

    clap = laion_clap.CLAP_Module(enable_fusion=False)
    device = "cuda"
    clap.load_ckpt() # download the default pretrained checkpoint.
    clap.to(device)

    audiobox = initialize_predictor()
    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float16)
    vae = pipe.vae.to(device)
    vae.eval()

    make_dict = lambda file_list: [{"path": file_path} for file_path in file_list]
    files, text_prompts = get_prompts('p2/audio-flamingo3/prompt.txt')
    text_embeddings = clap.get_text_embedding(text_prompts, use_tensor=True)
    target_embeddings = clap.get_audio_embedding_from_filelist(files, use_tensor=True)
    caption_similarity_vec = get_cosine_similarity(text_embeddings, target_embeddings).detach().cpu().numpy().tolist()
    print("captioning similarity vec:", caption_similarity_vec, "mean:", f'{np.mean(caption_similarity_vec)} +/- {np.std(caption_similarity_vec)}')

    # methodwise reports
    for i, (result_dir, method_name) in enumerate(zip(result_dirs, method_names)):
        generated_audio_files = sorted(list_audio_files(result_dir, prefix=prefixes[i], postfix=postfixes[i]))
        target_audio_files = filenames
        assert len(generated_audio_files) == len(target_audio_files) == len(filenames), f"Mismatch in number of files. {generated_audio_files} vs {target_audio_files} vs {filenames}"

        # evaluation: laion clap 
        files, text_prompts = get_prompts('p2/audio-flamingo3/prompt.txt')
        text_embeddings = clap.get_text_embedding(text_prompts, use_tensor=True)
        generated_embeddings = clap.get_audio_embedding_from_filelist(generated_audio_files, use_tensor=True)
        target_embeddings = clap.get_audio_embedding_from_filelist(target_audio_files, use_tensor=True)

        conditioning_similarity_vec = get_cosine_similarity(generated_embeddings, text_embeddings).detach().cpu().numpy().tolist()
        audio_similarity_vec = get_cosine_similarity(target_embeddings, generated_embeddings).detach().cpu().numpy().tolist()

        print("conditioning similarity vec:", conditioning_similarity_vec)
        print("audio similarity vec:", audio_similarity_vec)

        # evaluation: muq large
        muq_large_target_latent, muq_large_generated_latent = muq_large_get_latent(target_audio_files, device=device), muq_large_get_latent(generated_audio_files, device=device)
        muq_large_audio_similarity_vec = get_cosine_similarity(muq_large_target_latent, muq_large_generated_latent).detach().cpu().numpy().tolist()
        # evaluation: music2latent
        music2latent_target_latent, music2latent_generated_latent = music2latent_get_latent(target_audio_files), music2latent_get_latent(generated_audio_files)
        music2latent_audio_similarity_vec = get_cosine_similarity(music2latent_target_latent, music2latent_generated_latent).detach().cpu().numpy().tolist()
        # evaluation: stable audio similarity
        stable_audio_target_embeddings = batch_encode(target_audio_files, vae=vae, device=device, batch_size=1)[0]
        stable_audio_generated_embeddings = batch_encode(generated_audio_files, vae=vae, device=device, batch_size=1)[0]
        stable_audio_similarity_vec = get_cosine_similarity(stable_audio_target_embeddings, stable_audio_generated_embeddings).detach().cpu().numpy().tolist()
        # evaluation: audiobox aesthetics
        results = audiobox.forward(make_dict(generated_audio_files))
        plot_audiobox_results(results, generated_audio_files, save_path=f'p2/results/audiobox_aesthetics/{method_name}_audiobox_eval.png')

        # evaluation: melody accuracy
        accuracies = []
        for target_file, generated_file in zip(target_audio_files, generated_audio_files):
            acc = melody_accuracy(target_file, generated_file)
            accuracies.append(acc)
            print(f"Melody accuracy between {os.path.basename(target_file)} and {os.path.basename(generated_file)}: {acc:.4f}")

        reports[method_name] = {
            file: {
                "conditioning_similarity": conditioning_similarity_vec[i],
                "audio_similarity": audio_similarity_vec[i],
                "muq_large_audio_similarity": muq_large_audio_similarity_vec[i],
                "music2latent_audio_similarity": music2latent_audio_similarity_vec[i],
                "stable_audio_similarity": stable_audio_similarity_vec[i],
                "generated_audio_quality": results[i],
                "melody_accuracy": accuracies[i]
            } for i, file in enumerate(filenames)
        }

        reports["caption_similarity"] = {file: caption_similarity_vec[i] for i, file in enumerate(filenames)}

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(reports, f, indent=4, ensure_ascii=False)

    return reports

def make_filewise_reports(reports, filenames, save_path='p2/results/filewise_evaluation_report.json'):
    # make report for different files
    filewise_reports = {}
    audiobox = initialize_predictor()
    for method_name in reports.keys():
        for i, file in enumerate(filenames):
            if file not in filewise_reports:
                filewise_reports[file] = {}
            filewise_reports[file][method_name] = reports[method_name][file]
            
    for file in filenames:
        # target audio quality
        target_audio_quality = audiobox.forward([{"path": file}])[0]
        filewise_reports[file]["target_audio_quality"] = target_audio_quality
        filewise_reports[file]["caption_similarity"] = reports["caption_similarity"][file]

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(filewise_reports, f, indent=4, ensure_ascii=False)

    return filewise_reports

if __name__ == "__main__":
    overwrite = sys.argv[1].lower() in ("1", "true", "yes") if len(sys.argv) > 1 else False

    result_dirs = [
        "p2/musicgen_outputs",
        "p2/musicgen_outputs_wo_cond",
        "p2/muscontrollite_outputs",
        "p2/muscontrollite_melody_only_outputs",
        "p2/coco_mulla_outputs",
        "p2/coco_mulla_outputs"
    ]
    method_names = [
        "MusicGen",
        "MusicGen_wo_cond",
        "MuseControlLite",
        "MuseControlLite_melody_only",
        "CocoMulla",
        "CocoMUlla_chord"
    ]
    prefixes = [
        "test",
        "test",
        "test",
        "test",
        "test",
        "test",
    ]
    postfixes = [
        "",
        "",
        "",
        "",
        "chord-drums-midi",
        "chord-only"
    ]

    filenames = [f for f in list_audio_files('Deep_MIR_hw2/target_music_list_60s')]

    if os.path.exists('p2/results/evaluation_report.json') and not overwrite:
        with open('p2/results/evaluation_report.json', 'r', encoding='utf-8') as f:
            reports = json.load(f)
    else:
        reports = make_reports(result_dirs, method_names, filenames, prefixes, postfixes, save_path='p2/results/evaluation_report.json')
    if os.path.exists('p2/results/filewise_evaluation_report.json') and not overwrite:
        with open('p2/results/filewise_evaluation_report.json', 'r', encoding='utf-8') as f:
            filewise_reports = json.load(f)
    else:
        filewise_reports = make_filewise_reports(reports, filenames, save_path='p2/results/filewise_evaluation_report.json')