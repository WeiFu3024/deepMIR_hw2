# this file is to check whether text embedding similarity of af3 caption /audio embedding similarity = 1
import os
from laion_clap import CLAP_Module
from p2.list_target_audio import list_audio_files
from p2.read_condition import get_prompts
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from statsmodels import robust


def calculate_similarity(filelist, device='cuda:0'):
    model = CLAP_Module(enable_fusion=False)
    model.load_ckpt()
    model.to(device)

    target_embeddings = model.get_audio_embedding_from_filelist(filelist, use_tensor=True)
    reference_embeddings = model.get_audio_embedding_from_filelist(filelist, use_tensor=True)

    similarity_matrix = target_embeddings @ reference_embeddings.T

    return similarity_matrix.cpu().tolist()

def text_similarity(prompts, device='cuda:0'):
    model = CLAP_Module(enable_fusion=False)
    model.load_ckpt()
    model.to(device)

    text_embeddings = model.get_text_embedding(prompts, use_tensor=True)

    similarity_matrix = text_embeddings @ text_embeddings.T

    return similarity_matrix.cpu().tolist()

def analyze_similarity_matrices(audio_sim, text_sim,
                                eps=1e-8,
                                clip_percentiles=(1, 99),
                                save_dir='p2/results/audio-flamingo3'):
    os.makedirs(save_dir, exist_ok=True)

    # Flatten off-diagonal entries
    mask = ~np.eye(audio_sim.shape[0], dtype=bool)
    a = audio_sim[mask].astype(float).flatten()
    t = text_sim[mask].astype(float).flatten()

    # Basic checks
    assert a.shape == t.shape

    # Avoid zeros/negatives for log: if your sims can be <= 0, shift them up
    # Option A: if sims in [0,1], add small eps
    a_safe = a + eps
    t_safe = t + eps

    # Log-difference
    mask = (a_safe > 0) & (t_safe > 0)
    log_diff = np.log(a_safe[mask]) - np.log(t_safe[mask])   # = log(a/t)

    # Stats on log-diff
    median = np.median(log_diff)
    mad = stats.median_abs_deviation(log_diff)  # robust spread
    mean = np.mean(log_diff)
    trimmed_mean = stats.trim_mean(log_diff, 0.1)  # 10% trimmed mean
    std = np.std(log_diff)
    frac_pos = np.mean(log_diff > 0)

    print("Log-diff stats (log(audio)-log(text)):")
    print(f"  median={median:.4f}, mean={mean:.4f}, std={std:.4f}")
    print(f"  MAD={mad:.4f}, trimmed_mean={trimmed_mean:.4f}")
    print(f"  fraction log_diff>0 (audio>text) = {frac_pos:.3f}")

    # Correlations
    pearson_r, pearson_p = stats.pearsonr(a, t)
    spearman_rho, spearman_p = stats.spearmanr(a, t)
    print(f"Pearson r = {pearson_r:.4f} (p={pearson_p:.2e})")
    print(f"Spearman rho = {spearman_rho:.4f} (p={spearman_p:.2e})")

    # Robust linear fit (Theil-Sen) slope (text -> audio)
    theilsen = stats.theilslopes(a, t, 0.95)
    # theilslopes returns (slope, intercept, lower, upper)
    slope, intercept = theilsen[0], theilsen[1]
    print(f"Theil-Sen slope (audio vs text) = {slope:.4f}, intercept = {intercept:.4f}")

    # Clip extremes for plotting
    lowp, highp = np.percentile(log_diff, clip_percentiles)
    log_diff_clipped = np.clip(log_diff, lowp, highp)
    n_clipped = np.sum((log_diff < lowp) | (log_diff > highp))
    print(f"Clipping log-diff to {clip_percentiles} percentiles = [{lowp:.3f}, {highp:.3f}]")
    print(f"Fraction clipped = {n_clipped / log_diff.size:.4f}")

    #### Plot 1: histogram of log-diff (density normalized) ####
    plt.figure(figsize=(6,4))
    plt.hist(log_diff_clipped, bins=100, density=True, alpha=0.8)
    plt.axvline(0, color='k', linestyle='--', linewidth=1)  # parity line
    plt.xlabel('log(audio) - log(text)  (0 => parity)')
    plt.ylabel('Density')
    plt.title('Distribution of log(audio/text) (clipped)')
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'logdiff_hist_clipped.png'), dpi=150)
    plt.close()

    #### Plot 2: scatter audio vs text with identity and Theil-Sen fit ####
    plt.figure(figsize=(5,5))
    plt.scatter(t, a, s=6, alpha=0.4)
    # identity line
    lims = [min(t.min(), a.min()), max(t.max(), a.max())]
    plt.plot(lims, lims, 'k--', linewidth=1)
    # Theil-Sen fit line
    xs = np.array(lims)
    ys = slope * xs + intercept
    plt.plot(xs, ys, 'r-', linewidth=1, label=f'TS slope={slope:.2f}')
    plt.xlabel('Text similarity')
    plt.ylabel('Audio similarity')
    plt.title('Audio vs Text similarity (off-diagonal pairs)')
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'audio_vs_text_scatter.png'), dpi=150)
    plt.close()

    #### Optional: KDE or log-ratio histogram of original ratio (clipped) ####
    ratio = a_safe / t_safe
    lower, upper = np.percentile(ratio, clip_percentiles)
    ratio_clipped = np.clip(ratio, lower, upper)
    plt.figure(figsize=(6,4))
    plt.hist(ratio_clipped, bins=100, density=True, alpha=0.8)
    plt.xlabel('Audio / Text similarity (clipped)')
    plt.ylabel('Density')
    plt.title('Ratio distribution (clipped)')
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'ratio_hist_clipped.png'), dpi=150)
    plt.close()

    # Return values if you want to inspect further
    return {
        'log_diff': log_diff,
        'log_diff_clipped': log_diff_clipped,
        'ratio': ratio,
        'ratio_clipped': ratio_clipped,
        'pearson_r': pearson_r,
        'spearman_rho': spearman_rho,
        'theil_sen': theilsen
    }



if __name__ == "__main__":
    device = 'cuda:0'
    filelist = list_audio_files("Deep_MIR_hw2/reference_music_list_60s") + list_audio_files("Deep_MIR_hw2/target_music_list_60s")
    prompts = get_prompts("p2/audio-flamingo3/prompt_ref.txt")[1] + get_prompts("p2/audio-flamingo3/prompt.txt")[1]
    audio_sim = calculate_similarity(filelist, device=device)
    text_sim = text_similarity(prompts, device=device)

    # computing the distribution of the ratio between audio similarity and text similarity (omit diagonal elements)
    audio_sim = np.array(audio_sim)
    text_sim = np.array(text_sim)
    ratio = audio_sim / text_sim
    ratio[np.diag_indices_from(ratio)] = np.nan

    analyze_similarity_matrices(audio_sim, text_sim,
                                save_dir='p2/results/audio-flamingo3/similarity_analysis')