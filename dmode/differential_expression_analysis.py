import pandas as pd
import numpy as np
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from pydeseq2.utils import load_example_data
import matplotlib.pyplot as plt
import seaborn as sns
from dmode import DmodE

def merge_single_sample_feature_count_table(input_files: list, conditions: list, samplenames:list, output_file: str)->pd.DataFrame | dict:
    df_temp = pd.read_csv(input_files[0], sep="\t", header=1)
    df_construct = pd.DataFrame([[0 for i in range(len(samplenames))] for k in range(df_temp.shape[0])],columns=samplenames)
    df = pd.concat([df_temp.iloc[:,0],df_construct], axis = 1)
    df.columns = ["Name"] + samplenames
    condition_dict = dict(zip(samplenames, conditions))
    for input_file, samplename in zip(input_files, samplenames):
        df_temp = pd.read_csv(input_file, sep="\t", header=1)
        df[samplename] = df_temp["Counts"]
    df.to_csv(output_file, sep="\t", index=False)
    return df,condition_dict

def merge_single_sample_salmon_count_table(input_files: list, conditions: list, samplenames:list, output_file: str)->pd.DataFrame | dict:
    df_temp = pd.read_csv(input_files[0], sep = "\t", header = 0)
    df_temp["Name"] = [i.split(sep = "|")[0] for i in df_temp["Name"]]
    df_construct = pd.DataFrame([[0 for i in range(len(samplenames))] for k in range(df_temp.shape[0])],columns=samplenames)
    df = pd.concat([df_temp.iloc[:,0],df_construct], axis = 1)
    df.columns = ["Name"] + samplenames
    condition_dict = dict(zip(samplenames, conditions))
    for input_file, samplename in zip(input_files, samplenames):
        df_temp = pd.read_csv(input_file, sep = "\t", header = 0)
        df[samplename] = df_temp["NumReads"]
    df.to_csv(output_file, sep="\t", index=False)
    return df,condition_dict


def prepare_deseq_dataset(counts_df: pd.DataFrame, condition_dict: dict) -> DeseqDataSet | pd.DataFrame:
    counts_df.set_index("Name", inplace=True)
    deseq_dataset = DeseqDataSet(
        counts=counts_df,
        col_data=pd.DataFrame.from_dict(condition_dict, orient="index", columns=["condition"]),
        design_factors="condition",
    )
    deseq_dataset.fit_size_factors()
    deseq_dataset.fit_genewise_dispersions()
    deseq_dataset.fit_dispersion_trend()
    deseq_dataset.fit_dispersion_prior()
    deseq_dataset.fit_MAP_dispersions()
    deseq_dataset.fit_LFC()
    norm_counts = deseq_dataset.norm_counts
    return deseq_dataset, norm_counts
    
def differential_expression_analysis(counts_df: pd.DataFrame, condition_dict: dict, output_file: str, ref_level: str, first_level: str) -> pd.DataFrame:
    deseq_dataset= prepare_deseq_dataset(counts_df, condition_dict)
    deseq_stats = DeseqStats(
    deseq_dataset,
    contrast=["condition", first_level, ref_level],
    alpha=0.05,
    cooks_filter=True,
    independent_filter=True,
    )
    deseq_stats.run_wald_test()
    #deseq_stats.p_values
    if deseq_stats.independent_filter:
        deseq_stats._independent_filtering()
    else:
        deseq_stats._p_value_adjustment()
        #deseq_stats.padj
    result_df = pd.DataFrame(deseq_stats.summary())
    result_df.to_csv(output_file, sep="\t")
    return result_df

def differential_expression_volcano_plot(summary_df: pd.DataFrame, output_name: str, pvalue_threshold: float = 0.05, lfc_threshold: float = 1, ref_level: str = "control", first_level: str = "treatment"):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(summary_df['log2FoldChange'], -np.log10(summary_df['padj']), alpha=0.5)
    ax.axhline(-np.log10(pvalue_threshold), color='red', linestyle='--')
    ax.axvline(lfc_threshold, color='blue', linestyle='--')
    ax.axvline(-lfc_threshold, color='blue', linestyle='--')
    ax.set_xlabel('Log2 Fold Change')
    ax.set_ylabel('-Log10 Adjusted P-Value')
    ax.set_title(f"{first_level} vs {ref_level}")
    fig.savefig(f"{output_name}_volcano.svg", format="svg")
    fig.savefig(f"{output_name}_volcano.png", format="png")
    return fig

def differential_expression_ma_plot(summary_df: pd.DataFrame, output_name: str, pvalue_threshold: float = 0.05, lfc_threshold: float = 1, ref_level: str = "control", first_level: str = "treatment"):
    mean_expression = (summary_df['baseMean'])
    log2_fold_change = summary_df['log2FoldChange']
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(np.log2(mean_expression + 1), log2_fold_change, alpha=0.5)
    ax.axhline(lfc_threshold, color='blue', linestyle='--')
    ax.axhline(-lfc_threshold, color='blue', linestyle='--')
    ax.set_xlabel('Log2 Mean Expression')
    ax.set_ylabel('Log2 Fold Change')
    ax.set_title(f"{first_level} vs {ref_level}")
    fig.savefig(f"{output_name}_MAplot.svg", format="svg")
    fig.savefig(f"{output_name}_MAplot.png", format="png")
    return fig

def differential_expression_heatmap_pairwise(summary_df: pd.DataFrame, counts_df: pd.DataFrame, condition_dict: dict, output_name: str, pvalue_threshold: float = 0.05, lfc_threshold: float = 1, first_level: str = "treatment", ref_level: str = "control"):
    significant_genes = summary_df[(summary_df['padj'] < pvalue_threshold) & (abs(summary_df['log2FoldChange']) > lfc_threshold)].index
    first_level_samples = [sample for sample, condition in condition_dict.items() if condition == first_level]
    ref_level_samples = [sample for sample, condition in condition_dict.items() if condition == ref_level]
    relevant_samples = first_level_samples + ref_level_samples
    counts_df_filtered = counts_df[["Name"] + relevant_samples]
    counts_df_filtered = counts_df_filtered[counts_df['Name'].isin(significant_genes)]
    counts_df_filtered.set_index('Name', inplace=True)
    # Normalize counts for better visualization
    normalized_counts = np.log2(counts_df_filtered + 1)
    # Create a color palette for conditions
    condition_colors = {condition: idx for idx, condition in enumerate(set(condition_dict.values()))}
    col_colors = [condition_colors[condition_dict[sample]] for sample in normalized_counts.columns]
    # Plot heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.clustermap(normalized_counts, col_colors=col_colors, cmap='viridis', standard_scale=0, ax=ax)
    fig.savefig(f"{output_name}_heatmap.svg", format="svg")
    fig.savefig(f"{output_name}_heatmap.png", format="png")
    return fig

def differential_expression_heatmap_all_conditions(summary_df: pd.DataFrame, counts_df: pd.DataFrame, condition_dict: dict, output_name: str, pvalue_threshold: float = 0.05, lfc_threshold: float = 1):
    significant_genes = summary_df[(summary_df['padj'] < pvalue_threshold) & (abs(summary_df['log2FoldChange']) > lfc_threshold)].index
    counts_df_filtered = counts_df[["Name"] + list(condition_dict.keys())]
    counts_df_filtered = counts_df_filtered[counts_df['Name'].isin(significant_genes)]
    counts_df_filtered.set_index('Name', inplace=True)
    # Normalize counts for better visualization
    normalized_counts = np.log2(counts_df_filtered + 1)
    # Create a color palette for conditions
    condition_colors = {condition: idx for idx, condition in enumerate(set(condition_dict.values()))}
    col_colors = [condition_colors[condition_dict[sample]] for sample in normalized_counts.columns]
    # Plot heatmap
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.clustermap(normalized_counts, col_colors=col_colors, cmap='viridis', standard_scale=0, ax=ax)
    fig.savefig(f"{output_name}_heatmap_all_conditions.svg", format="svg")
    fig.savefig(f"{output_name}_heatmap_all_conditions.png", format="png")
    return fig

