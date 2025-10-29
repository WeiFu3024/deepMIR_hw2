import os
import argparse
from typing import List
import torch
import torchaudio
import numpy as np
from tqdm import tqdm
from torch.nn import CosineSimilarity
from diffusers import StableAudioPipeline
import matplotlib.pyplot as plt
from p1.utils import *

# -- helpers --
def list_audio_files(folder: str):
    exts = ('.wav', '.mp3', '.flac', '.ogg')
    out = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(exts):
                out.append(os.path.join(root, f))
    return sorted(out)

def load_and_prepare(path: str, target_sr=44100, target_channels=2, max_samples=None, device='cpu'):
    wav, sr = torchaudio.load(path)  # [channels, samples]
    if sr != target_sr:
        wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
    # ensure channel count
    if wav.shape[0] < target_channels:
        wav = wav.repeat(target_channels, 1)
    elif wav.shape[0] > target_channels:
        wav = wav[:target_channels]
    # truncate if requested
    if max_samples is not None and wav.shape[1] > max_samples:
        wav = wav[:, :max_samples]
    # ensure float32 range
    wav = wav.clamp(-1.0, 1.0)
    return wav.to(device)

def batch_encode(file_list: List[str], vae, device, batch_size=4, target_sr=44100, max_samples=2097152):
    embeddings = []
    filenames = []
    vae.eval()
    cs = CosineSimilarity(dim=1)  # placeholder not used here
    for i in range(0, len(file_list), batch_size):
        batch_files = file_list[i:i+batch_size]
        audios = []
        for p in batch_files:
            aud = load_and_prepare(p, target_sr=target_sr, target_channels=2, max_samples=max_samples, device='cpu')
            audios.append(aud)
        # stack into B,C,T and move to device and dtype
        batch = torch.stack(audios).to(dtype=torch.float16).to(device)  # [B, C, T]
        with torch.no_grad():
            latent = vae.encode(batch).latent_dist.sample()  # [B, C_latent, T_latent]
        # mean-pool time axis -> [B, C_latent]
        emb = latent.mean(dim=2).float().cpu()
        # normalize
        emb = emb / (emb.norm(dim=1, keepdim=True) + 1e-8)
        embeddings.append(emb)
        filenames.extend(batch_files)
    if len(embeddings) == 0:
        return torch.empty(0), []
    embeddings = torch.cat(embeddings, dim=0)
    return embeddings, filenames

def inference_stable_audio_similarity(target_dir, reference_dir, device='cuda', batch_size=1, max_samples=2097152):
    pipe = StableAudioPipeline.from_pretrained("stabilityai/stable-audio-open-1.0", torch_dtype=torch.float16)
    vae = pipe.vae.to(device)
    vae.eval()

    ref_files = list_audio_files(reference_dir)
    tgt_files = list_audio_files(target_dir)
    if len(ref_files) == 0 or len(tgt_files) == 0:
        raise SystemExit("No audio files found in reference/target directories")

    ref_emb, ref_names = batch_encode(ref_files, vae, device=device, batch_size=batch_size, max_samples=max_samples)
    tgt_emb, tgt_names = batch_encode(tgt_files, vae, device=device, batch_size=batch_size, max_samples=max_samples)
    sim_mat = get_similarity_matrix(tgt_emb, ref_emb)  # [Nt, Nr]
    top_1_value, top_1_indice = get_top_k_similar(sim_mat, k=1)
    top_1_value, top_1_indice = top_1_value.squeeze(1), top_1_indice.squeeze(1) # squeeze to (n_targets,)
    
    # clear model from GPU
    del vae
    torch.cuda.empty_cache()
    
    return {
        "top_1_value": top_1_value.cpu().tolist(),
        "top_1_indice": top_1_indice.cpu().tolist(),
        "similarity_matrix": sim_mat.cpu().tolist()
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", type=str, default="stabilityai/stable-audio-open-1.0")
    p.add_argument("--reference-dir", type=str, required=True)
    p.add_argument("--target-dir", type=str, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--max-samples", type=int, default=2097152, help="truncate audio samples (default same as your encode script)")
    p.add_argument("--out-dir", type=str, default="p1/results/stable_audio_similarity")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # load pipeline and vae
    pipe = StableAudioPipeline.from_pretrained(args.model_name, torch_dtype=torch.float16)
    vae = pipe.vae.to(args.device)
    vae.eval()

    ref_files = list_audio_files(args.reference_dir)
    tgt_files = list_audio_files(args.target_dir)
    if len(ref_files) == 0 or len(tgt_files) == 0:
        raise SystemExit("No audio files found in reference/target directories")

    print(f"Encoding {len(ref_files)} reference files and {len(tgt_files)} target files using VAE on {args.device}")

    ref_emb, ref_names = batch_encode(ref_files, vae, device=args.device, batch_size=args.batch_size, max_samples=args.max_samples)
    tgt_emb, tgt_names = batch_encode(tgt_files, vae, device=args.device, batch_size=args.batch_size, max_samples=args.max_samples)

    sim_mat = get_similarity_matrix(tgt_emb, ref_emb)  # [Nt, Nr]
    top_vals, top_idxs = get_top_k_similar(sim_mat, k=args.top_k)

    # save textual top-k results
    out_txt = os.path.join(args.out_dir, f"top_{args.top_k}_similar_audios.txt")
    with open(out_txt, "w") as f:
        for i, tgt in enumerate(tgt_names):
            f.write(f"Target: {tgt}\n")
            for val, idx in zip(top_vals[i].tolist(), top_idxs[i].tolist()):
                f.write(f"  Ref: {ref_names[idx]}, sim: {val:.4f}\n")
            f.write("\n")

    # save similarity matrix image
    sim_np = sim_mat.cpu().numpy()
    max_text_length = 20
    plot_similarity_matrix(sim_np,
                           x_labels=[os.path.basename(x)[:max_text_length].replace('.wav', '') for x in ref_names],
                           y_labels=[os.path.basename(y)[:max_text_length].replace('.wav', '') for y in tgt_names],
                           save_path=os.path.join(args.out_dir, "similarity_matrix.png"))

    print("Done. Results in", args.out_dir)

if __name__ == "__main__":
    main()