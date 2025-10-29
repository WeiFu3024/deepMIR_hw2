import os
import json
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt

def average_results(json_path='p1/results/musicgen_evaluation_results.json'):
    """
    Computes and prints the average and standard deviation for all metrics
    across all target files for each audio generation model (e.g., MusicGen).
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    # The outer keys are the generation models (e.g., "MusicGen")
    models = list(data.keys())

    # List of all similarity metrics present in the data
    similarity_metrics = [
        # "caption_similarity", 
        "conditioning_similarity",
        "audio_similarity",
        "muq_large_audio_similarity",
        "music2latent_audio_similarity",
        "stable_audio_similarity"
    ]
    
    # List of all quality and accuracy metrics
    quality_metrics = ["CE", "CU", "PC", "PQ"]
    accuracy_metric = "melody_accuracy"

    summary = {m: defaultdict(list) for m in models}

    for model, results_by_file in data.items():
        if model == "caption_similarity":
            continue    # skip caption similarity as it's not a generation model
        for filename, metrics in results_by_file.items():
            # 1. Similarity Metrics (Direct access)
            for met in similarity_metrics:
                summary[model][met].append(metrics.get(met, np.nan))

            # 2. Quality Metrics (Nested under 'generated_audio_quality')
            quality = metrics.get("generated_audio_quality", {})
            for q in quality_metrics:
                summary[model][q].append(quality.get(q, np.nan))
            
            # 3. Melody Accuracy (Direct access)
            summary[model][accuracy_metric].append(metrics.get(accuracy_metric, np.nan))

    # Compute overall averages
    report = {}
    for model in models:
        report[model] = {}
        for k, v in summary[model].items():
            # Filter out NaNs if some metrics were missing for a file
            clean_v = [x for x in v if not np.isnan(x)]
            if clean_v:
                report[model][k] = (float(np.mean(clean_v)), float(np.std(clean_v)))
            else:
                report[model][k] = (np.nan, np.nan)


    for model, stats in report.items():
        print(f"\n=== {model} ===")
        # Print similarity metrics
        for metric in similarity_metrics:
            mean, std = stats.get(metric, (np.nan, np.nan))
            print(f"{metric}: {mean:.3f} ± {std:.3f}")
            
        # Print melody accuracy
        mean, std = stats.get(accuracy_metric, (np.nan, np.nan))
        print(f"{accuracy_metric}: {mean:.3f} ± {std:.3f}")
        
        # Print quality metrics on a single line
        quality_str = ", ".join([f"{q}: {stats.get(q, (np.nan, np.nan))[0]:.3f} ± {stats.get(q, (np.nan, np.nan))[1]:.3f}" for q in quality_metrics])
        print(quality_str)

    return report


def make_table(reports):
    """
    This function is primarily for generating a per-file table, which is
    less useful for this new data format (which has one row per model per file).
    We will modify it to create an overall average table from the `average_results` report.
    """
    
    # We will use the output of average_results() for this table
    print("\n\n--- Overall Averages Table (MusicGen Data Format) ---")
    
    # Define metrics for the table columns
    similarity_metrics = [
        # "caption_similarity", 
        "conditioning_similarity",
        "audio_similarity",
        "muq_large_audio_similarity",
        "music2latent_audio_similarity",
        "stable_audio_similarity"
    ]
    quality_metrics = ["CE", "CU", "PC", "PQ"]
    accuracy_metric = "melody_accuracy"

    headers = (
        ["Model"] + 
        [m.replace('_similarity', '').title().replace('_', ' ') for m in similarity_metrics] + 
        [accuracy_metric.title().replace('_', ' ')] + 
        quality_metrics
    )
    
    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    
    for model, stats in reports.items():
        row = [model]
        
        # Similarity Metrics
        for met in similarity_metrics:
            mean = stats.get(met, (np.nan, np.nan))[0]
            row.append(f"{mean:.3f}")
            
        # Melody Accuracy
        mean = stats.get(accuracy_metric, (np.nan, np.nan))[0]
        row.append(f"{mean:.3f}")
        
        # Quality Metrics
        for q in quality_metrics:
            mean = stats.get(q, (np.nan, np.nan))[0]
            row.append(f"{mean:.3f}")
        
        print("| " + " | ".join(row) + " |")


# The plotting function remains largely the same, only needing updated metric lists
def plot_average(average_report, save_path=['p2/results/average_plot_similarity_gen.png', 'p2/results/average_plot_quality_gen.png']):
    
    similarity_metrics = [
        # "caption_similarity", 
        "conditioning_similarity",
        "audio_similarity",
        "muq_large_audio_similarity",
        "music2latent_audio_similarity",
        "stable_audio_similarity",
        "melody_accuracy"
    ]
    quality_metrics = ["CE", "CU", "PC", "PQ"]

    # Ensure output directory exists
    for path in save_path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
    models = list(average_report.keys())
    models.remove("caption_similarity") if "caption_similarity" in models else None
    
    # Plotting loop for Similarity/Accuracy and Quality metrics
    for metrics_to_plot, path, y_label in zip(
        [similarity_metrics, quality_metrics], 
        save_path, 
        ['Similarity/Accuracy Score', 'Audio Quality Score']
    ):
        
        x = np.arange(len(metrics_to_plot))
        width = 0.15 # Bar width
        
        fig, ax = plt.subplots(figsize=(16, 6))

        for i, m in enumerate(models):
            means = [average_report[m].get(met, (np.nan, np.nan))[0] for met in metrics_to_plot]
            stds = [average_report[m].get(met, (np.nan, np.nan))[1] for met in metrics_to_plot]
            
            # Filter out NaNs for plotting (matplotlib bar doesn't handle NaNs easily)
            plot_means = [mean if not np.isnan(mean) else 0 for mean in means]
            plot_stds = [std if not np.isnan(std) else 0 for std in stds]
            
            ax.bar(x + i*width, plot_means, width, yerr=plot_stds, label=m)

        ax.set_ylabel(y_label)
        ax.set_title(os.path.basename(path).replace('.png', '').replace('_', ' ').title())
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels([m.title().replace('_', ' ') for m in metrics_to_plot], rotation=15, ha='right')
        ax.legend(loc='upper right')
        
        # Set appropriate limits for visibility
        if 'similarity' in path:
             ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

if __name__ == "__main__":
    json_path = 'p2/results/evaluation_report.json'
    print("Computing Overall Averages for Audio Generation Models...")
    average_report = average_results(json_path=json_path)

    # The original make_table and plot_average now use the output of average_results
    make_table(average_report)
    
    print("\n\nGenerating Plots...")
    plot_average(average_report)
    print("Analysis complete. Check the console output and generated plot files.")