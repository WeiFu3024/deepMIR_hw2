import os
import json
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import pandas as pd


def average_results(json_path='p1/results/evaluation_results.json'):
    with open(json_path, "r") as f:
        data = json.load(f)

    methods = ["target", "stable_audio_similarity", "clap", "muq_large", "music2latent"]
    metrics = methods.copy()
    metrics.remove("target")
    summary = {m: defaultdict(list) for m in methods}

    for target, result in data.items():
        for m in methods:
            if m == "target":
                for met in metrics:
                    summary[m][met+"_similarity"].append(1.0)  # Target similarity is always 1.0
                for q in ["CE", "CU", "PC", "PQ"]:
                    summary[m][q].append(result["target_audio_quality"][q])
                summary[m]["melody"].append(1.0)    # Target melody accuracy is always 1.0
            else:
                # Similarity
                for (i, met) in enumerate(metrics):
                    summary[m][met+"_similarity"].append(result["metrics"][m][i])
                # Quality
                for q in ["CE", "CU", "PC", "PQ"]:
                    summary[m][q].append(result["retrieved_audio_quality"][m][q])
                # Melody accuracy
                summary[m]["melody"].append(result["melody_accuracy"][m])

    # Compute overall averages
    report = {}
    for m in methods:
        report[m] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in summary[m].items()}

    for m, stats in report.items():
        print(f"\n=== {m} ===")
        for i, metric in enumerate(metrics):
            print(f"{metric}_similarity: {stats[metric+'_similarity'][0]:.3f} ± {stats[metric+'_similarity'][1]:.3f}")
        print(f"Melody accuracy: {stats['melody'][0]:.3f} ± {stats['melody'][1]:.3f}")
        print(f"CE: {stats['CE'][0]:.3f} ± {stats['CE'][1]:.3f}, CU: {stats['CU'][0]:.3f} ± {stats['CU'][1]:.3f}, PC: {stats['PC'][0]:.3f} ± {stats['PC'][1]:.3f}, PQ: {stats['PQ'][0]:.3f} ± {stats['PQ'][1]:.3f}")

    return report

def get_value(reports, filename, metric):
    v = reports[filename]
    for key in metric:
        v = v[key]
    return v

def make_table(reports):
    # current method does not support target
    methods = ["stable_audio_similarity", "clap", "muq_large", "music2latent"]
    metrics =   [
                    ["melody_accuracy", "method"], 
                    ["retrieved_audio_quality", "method", "CE"], 
                    ["retrieved_audio_quality", "method", "CU"], 
                    ["retrieved_audio_quality", "method", "PC"], 
                    ["retrieved_audio_quality", "method", "PQ"]
                ]   # "method" will be replaced with actual method name later

    metrics_name = ["Melody Accuracy", "CE", "CU", "PC", "PQ"]
    replace_method = lambda metric, method: [m if m != "method" else method for m in metric]
    headers = ["Filename", "Method", "Melody Accuracy", "CE", "CU", "PC", "PQ"]
    filenames = reports.keys()
    print("\t".join(headers))
    max_fn_length = 10

    for fn in filenames:
        print("")
        rows = [f"({os.path.basename(fn)[:max_fn_length]}):\n"]
        stats = reports[fn]["retrieved_audio_quality"]
        for method in methods:
            rows.append(method + ": ")
            rows.extend([f"{metrics_name[m]} {get_value(reports, fn, replace_method(metric, method)):.3f}" for m, metric in enumerate(metrics)] + ["\n"])
        print("\t".join(rows))

def plot_average(average_report, save_path=['p1/results/average_plot_similarity.png', 'p1/results/average_plot_quality.png']):
    similarity_metrics = [met for met in average_report['stable_audio_similarity'].keys() if ('similarity' in met or met == 'melody') and (met != 'stable_audio_similarity')]  # sorry, bad naming
    quality_metrics = [met for met in average_report['stable_audio_similarity'].keys() if met not in similarity_metrics]

    for path in save_path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    methods = list(average_report.keys())
    
    for metrics_to_plot, save_path in zip([similarity_metrics, quality_metrics], save_path):
        x = np.arange(len(metrics_to_plot))
        width = 0.15

        fig, ax = plt.subplots(figsize=(20, 6))

        for i, m in enumerate(methods):
            means = [average_report[m][met][0] for met in metrics_to_plot]
            stds = [average_report[m][met][1] for met in metrics_to_plot]
            ax.bar(x + i*width, means, width, yerr=stds, label=m)

        ax.set_ylabel('Similarity Scores')
        ax.set_title(os.path.basename(save_path).replace('.png', '').replace('_', ' ').title())
        ax.set_xticks(x + width * (len(methods) - 1) / 2)
        ax.set_xticklabels(metrics_to_plot)
        ax.legend(loc='upper right')

        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

def scatter_plot(reports, metric, save_path='p2/results/scatter_plot.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    values = {}
    for filename, stats in reports.items():
        # print(stats)
        methods = stats["method"]
        for i, m in enumerate(methods):
            retrival_similarity = stats["metrics"][m][i]    # diagonal element
            melody_acc = stats[metric][m]
            if values.get(m) is None:
                values[m] = [(retrival_similarity, melody_acc)]
            else:
                values[m].append((retrival_similarity, melody_acc))
    plt.figure(figsize=(10, 8))
    for m, vals in values.items():
        x = [v[0] for v in vals]
        y = [v[1] for v in vals]
        plt.scatter(x, y, label=m)
    plt.xlabel('Retrieval Similarity')
    plt.ylabel(metric.replace('_', ' ').title())
    plt.title(f'Scatter Plot of Retrieval Similarity vs {metric.replace("_", " ").title()}')
    plt.legend()
    plt.savefig(save_path)

def correlation_analysis(data, save_path='p1/results/correlation_matrix.png'):
    """
    Compute Pearson correlations between the retrieved similarity values
    (diagonal of `metrics`) and all other metrics like CE, CU, PC, PQ, melody.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    methods = ["stable_audio_similarity", "clap", "muq_large", "music2latent"]
    all_records = []

    for filename, stats in data.items():
        for i, m in enumerate(methods):
            # The "retrieval similarity" is the diagonal metric (method vs itself)
            retrieved_similarity = stats["metrics"][m][i]

            record = {
                "method": m,
                "retrieved_similarity": retrieved_similarity,
                "melody_accuracy": stats["melody_accuracy"][m],
            }

            # Add quality metrics
            for q in ["CE", "CU", "PC", "PQ"]:
                record[q] = stats["retrieved_audio_quality"][m][q]

            # Also include cross-similarities with other methods (optional)
            for j, m2 in enumerate(methods):
                record[f"{m2}_similarity"] = stats["metrics"][m][j]

            all_records.append(record)

    # Convert to DataFrame
    df = pd.DataFrame(all_records)
    # Compute correlations
    corr = df.corr(numeric_only=True)

    # Plot heatmap with numeric annotations
    plt.figure(figsize=(12, 10))
    im = plt.imshow(corr, cmap='coolwarm', interpolation='nearest', vmin=-1, vmax=1)
    plt.colorbar(im, label='Correlation Coefficient')
    plt.title("Correlation between Retrieved Similarity and Other Metrics")

    # Tick labels
    labels = corr.columns.tolist()
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.yticks(range(len(labels)), labels)

    # Annotate each cell with the numeric value
    ax = plt.gca()
    n = corr.shape[0]
    for i in range(n):
        for j in range(n):
            val = corr.values[i, j]
            color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha='center', va='center', color=color)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    # Print out correlations with retrieved_similarity for clarity
    for m in methods:
        sub = df[df["method"] == m]
        print(f"\n=== Correlations for {m} ===")
        corr_sub = sub.corr(numeric_only=True)
        print(corr_sub["retrieved_similarity"].sort_values(ascending=False))

    return corr

if __name__ == "__main__":
    with open('p1/results/evaluation_results.json', "r") as f:
        data = json.load(f)
    make_table(data)

    print("\n\nOverall Averages:")
    average_report = average_results()
    # print(average_report)
    plot_average(average_report)
    scatter_plot(data, 'melody_accuracy', save_path='p1/results/scatter_plot_melody_accuracy.png')
    correlation_analysis(data, save_path='p1/results/correlation_matrix.png')