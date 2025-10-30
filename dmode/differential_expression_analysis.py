import pandas as pd
import numpy as np
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats

import matplotlib.pyplot as plt
import seaborn as sns
import os
from dmode.utility import parse_gtf, gtf_to_df 


def merge_single_sample_feature_count_tables(input_files: list, conditions: list, samplenames:list, output_folder: str)->pd.DataFrame | dict:
    df_temp = pd.read_csv(input_files[0], sep="\t", header=1)
    df_construct = pd.DataFrame([[0 for i in range(len(samplenames))] for k in range(df_temp.shape[0])],columns=samplenames)
    df = pd.concat([df_temp.iloc[:,0],df_construct], axis = 1)
    df.columns = ["Name"] + samplenames
    condition_dict = dict(zip(samplenames, conditions))
    for input_file, samplename in zip(input_files, samplenames):
        df_temp = pd.read_csv(input_file, sep="\t", header=1)
        df_temp.columns = ['Geneid', 'Chr', 'Start', 'End', 'Strand', 'Length','Counts']
        df[samplename] = df_temp['Counts']
    output_file = os.path.join(output_folder,"merged_feature_counts.tsv")
    df.to_csv(output_file, sep="\t", index=False)
    return df,condition_dict

def merge_single_sample_salmon_count_tables(input_files: list, conditions: list, samplenames:list, output_folder: str)->pd.DataFrame | dict:
    df_temp = pd.read_csv(input_files[0], sep = "\t", header = 0)
    df_temp["Name"] = [i.split(sep = "|")[0] for i in df_temp["Name"]]
    df_construct = pd.DataFrame([[0 for i in range(len(samplenames))] for k in range(df_temp.shape[0])],columns=samplenames)
    df = pd.concat([df_temp.iloc[:,0],df_construct], axis = 1)
    df.columns = ["Name"] + samplenames
    condition_dict = dict(zip(samplenames, conditions))
    for input_file, samplename in zip(input_files, samplenames):
        df_temp = pd.read_csv(input_file, sep = "\t", header = 0)
        df[samplename] = df_temp["NumReads"]
    output_file = os.path.join(output_folder,"merged_salmon_counts.tsv")
    df.to_csv(output_file, sep="\t", index=False)
    return df,condition_dict


def prepare_deseq_dataset(counts_df: pd.DataFrame, condition_dict: dict) -> DeseqDataSet | pd.DataFrame:
    counts_df_iteration = pd.DataFrame(counts_df.set_index("Name", inplace=False))
    #Transform every number to integer
    counts_df_iteration = counts_df_iteration.astype(int)
    metadata_df = pd.DataFrame.from_dict(condition_dict, orient="index", columns=["condition"])
    deseq_dataset = DeseqDataSet(
        counts=counts_df_iteration.T,
        metadata=metadata_df,
        design="condition"
    )
    deseq_dataset.fit_size_factors()
    deseq_dataset.fit_genewise_dispersions()
    deseq_dataset.fit_dispersion_trend()
    deseq_dataset.fit_dispersion_prior()
    deseq_dataset.fit_MAP_dispersions()
    deseq_dataset.fit_LFC()
    deseq_dataset.refit()
    norm_counts = deseq_dataset.layers["normed_counts"].T
    gene_ids = list(deseq_dataset.var.index)
    samples = list(deseq_dataset.obs.index)
    norm_counts = pd.DataFrame(norm_counts, index = gene_ids, columns = samples)
    return deseq_dataset, norm_counts
    
def diff_exp_analysis(counts_df: pd.DataFrame, condition_dict: dict, output_folder: str, ref_level: str, first_level: str, alpha: str=0.05, operational_level:str = "genome", gtf_file:str = "") -> pd.DataFrame:
    deseq_dataset, norm_counts = prepare_deseq_dataset(counts_df, condition_dict)
    deseq_stats = DeseqStats(
    deseq_dataset,
    contrast=["condition", ref_level, first_level],
    alpha=alpha,
    cooks_filter=True,
    independent_filter=True,
    )
    deseq_stats.run_wald_test()
    #deseq_stats.p_values
    # if deseq_stats.independent_filter:
    #     deseq_stats._independent_filtering()
    # else:
    deseq_stats._p_value_adjustment()
        #deseq_stats.padj
    deseq_stats.summary()
    result_df = deseq_stats.results_df
    if not os.path.exists(os.path.join(output_folder,f"{ref_level}_VS_{first_level}")):
        os.makedirs(os.path.join(output_folder,f"{ref_level}_VS_{first_level}"), exist_ok=True)
    gtf_df = gtf_to_df(gtf_file)
    if operational_level == "genome":
        gtf_df = gtf_df[gtf_df["feature"] == "gene"]
        result_df = result_df.merge(gtf_df, left_index=True, right_on="gene_id", how="inner")
    elif operational_level == "transcriptome":
        gtf_df = gtf_df[gtf_df["feature"] == "transcript"]
        result_df = result_df.merge(gtf_df, left_index=True, right_on="transcript_id", how="inner")
    output_file = os.path.join(output_folder,f"{ref_level}_VS_{first_level}",f"{ref_level}_VS_{first_level}_{operational_level}_diff_expression_results.tsv")
    result_df.to_csv(output_file, sep="\t")
    output_file2 = os.path.join(output_folder,f"{ref_level}_VS_{first_level}",f"{ref_level}_VS_{first_level}_{operational_level}_diff_expression_normalized_counts.tsv")
    norm_counts.to_csv(output_file2,sep="\t")
    return result_df

def diff_exp_volcano_plot(result_df: pd.DataFrame, output_folder: str, pvalue_threshold: float = 0.05, lfc_threshold: float = 1, ref_level: str = "control", first_level: str = "treatment", operational_level: str = "genome"):
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(result_df['log2FoldChange'], -np.log10(result_df['padj']), color="gray", alpha=pvalue_threshold)
    ax.axhline(-np.log10(pvalue_threshold), color='black', linestyle='--')
    ax.axvline(lfc_threshold, color='black', linestyle='--')
    ax.axvline(-lfc_threshold, color='black', linestyle='--')
    ax.set_xlabel('Log2 Fold Change')
    ax.set_ylabel('-Log10 Adjusted P-Value')
    ax.set_title(f"{ref_level} vs {first_level}")
    ## Color code upregulated and downregulated genes
    upregulated = result_df[(result_df["padj"] < pvalue_threshold) & (result_df["log2FoldChange"] > lfc_threshold)]
    downregulated = result_df[(result_df["padj"] < pvalue_threshold) & (result_df["log2FoldChange"] < -lfc_threshold)]
    ax.scatter(upregulated["log2FoldChange"], -np.log10(upregulated["padj"]), color="red", alpha=0.7, label=f"Significant increase (alpha={int(pvalue_threshold*100)}%)")
    ax.scatter(downregulated["log2FoldChange"], -np.log10(downregulated["padj"]), color="blue", alpha=0.7, label=f"Significant decrease (alpha={int(pvalue_threshold*100)}%)")
    
    if operational_level == "genome":
        name = "gene_name"
    elif operational_level == "transcriptome":
        name = "transcript_name"
    
    # Annotate blue points
    for exp_diff_i, neg_log_p_i, positions_i in zip(downregulated["log2FoldChange"], -np.log10(downregulated["padj"]), downregulated[name]):
        ax.text(exp_diff_i, neg_log_p_i, str(positions_i), 
        fontsize=6, color='blue', ha='center', va='bottom')
                                                            
    # Annotate red points
    for exp_diff_i, neg_log_p_i, positions_i in zip(upregulated["log2FoldChange"], -np.log10(upregulated["padj"]), upregulated[name]):
        ax.text(exp_diff_i, neg_log_p_i, str(positions_i), 
        fontsize=6, color='red', ha='center', va='bottom')
    
        
    ax.legend()
    if not os.path.exists(os.path.join(output_folder,f"{ref_level}_VS_{first_level}")):
        os.makedirs(os.path.join(output_folder,f"{ref_level}_VS_{first_level}"), exist_ok=True)
    output_name = os.path.join(output_folder,f"{ref_level}_VS_{first_level}",f"{ref_level}_VS_{first_level}_{operational_level}")
    fig.savefig(f"{output_name}_volcano.svg", format="svg")
    fig.savefig(f"{output_name}_volcano.png", format="png")
    return fig

def diff_exp_ma_plot(result_df: pd.DataFrame, output_folder: str, pvalue_threshold: float = 0.05, lfc_threshold: float = 1, ref_level: str = "control", first_level: str = "treatment", operational_level: str = "genome"):
    mean_expression = (result_df['baseMean'])
    log2_fold_change = result_df['log2FoldChange']
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(np.log2(mean_expression + 1), log2_fold_change, c = ["black" if p > pvalue_threshold else "red" for p in result_df['padj']], alpha=0.5)
    ax.axhline(lfc_threshold, color='blue', linestyle='--')
    ax.axhline(-lfc_threshold, color='blue', linestyle='--')
    ax.set_xlabel('Log2 Mean Expression')
    ax.set_ylabel('Log2 Fold Change')
    ax.set_title(f"{ref_level} vs {first_level}")
    if not os.path.exists(os.path.join(output_folder,f"{ref_level}_VS_{first_level}")):
        os.makedirs(os.path.join(output_folder,f"{ref_level}_VS_{first_level}"), exist_ok=True)
    output_name = os.path.join(output_folder,f"{ref_level}_VS_{first_level}",f"{ref_level}_VS_{first_level}_{operational_level}")
    fig.savefig(f"{output_name}_MAplot.svg", format="svg")
    fig.savefig(f"{output_name}_MAplot.png", format="png")
    return fig

def diff_exp_heatmap_pairwise(result_df: pd.DataFrame, counts_df: pd.DataFrame, condition_dict: dict, output_folder: str, pvalue_threshold: float = 0.05, lfc_threshold: float = 1, first_level: str = "treatment", ref_level: str = "control", operational_level: str = "genome"):
    if operational_level == "genome":
        significant_genes = result_df[result_df['padj'] < pvalue_threshold]["gene_id"]
        if list(significant_genes) == []:
            print("No significant genes found for the given thresholds. Top 30 will be chosen.")
            significant_genes = result_df.sort_values(by="padj",ascending=True).head(30)["gene_id"]
    elif operational_level == "transcriptome":
        significant_genes = result_df[result_df['padj'] < pvalue_threshold]["transcript_id"]
        if list(significant_genes) == []:
            print("No significant genes found for the given thresholds. Top 30 will be chosen.")
            significant_genes = result_df.sort_values(by="padj",ascending=True).head(30)["transcript_id"]
    reference_samples = [sample for sample, condition in condition_dict.items() if condition == ref_level]
    first_level_samples = [sample for sample, condition in condition_dict.items() if condition == first_level]
    relevant_samples = reference_samples + first_level_samples
    counts_df_temp = counts_df.set_index("Name", inplace=False, drop=True)
    counts_df_filtered = pd.DataFrame(counts_df_temp[relevant_samples])
    counts_df_filtered = counts_df_filtered[counts_df_filtered.index.isin(significant_genes)]
    if operational_level == "genome":
        counts_df_filtered = pd.merge(counts_df_filtered, result_df[["gene_id","gene_name"]], left_index=True, right_on="gene_id", how="left")
        counts_df_filtered.set_index("gene_name", inplace=True, drop=True)
        counts_df_filtered.drop(columns="gene_id", inplace=True)
    elif operational_level == "transcriptome":
        counts_df_filtered = pd.merge(counts_df_filtered, result_df[["transcript_id","transcript_name"]], left_index=True, right_on="transcript_id", how="left")
        counts_df_filtered.set_index("transcript_name", inplace=True, drop=True)
        counts_df_filtered.drop(columns="transcript_id", inplace=True)
    # Normalize counts for better visualization
    normalized_counts = np.log2(counts_df_filtered + 1)
    top_ids = normalized_counts.var(axis=1).nlargest(50).index
    normalized_counts = normalized_counts.loc[top_ids]
    normalized_counts.columns = counts_df_filtered.columns
    
    # Create a color palette for conditions
    cmap = plt.get_cmap("tab20c")
    condition_colors = {condition: idx for idx, condition in enumerate(set(condition_dict.values()))}
    col_colors = [cmap(condition_colors[condition_dict[sample]]) for sample in normalized_counts.columns]
    # Plot heatmap
    #fig, ax = plt.subplots(figsize=(12, 10))
    fig = sns.clustermap(normalized_counts, xticklabels=True, yticklabels=True, col_colors=col_colors, standard_scale=0)
    if not os.path.exists(os.path.join(output_folder,f"{ref_level}_VS_{first_level}")):
        os.makedirs(os.path.join(output_folder,f"{ref_level}_VS_{first_level}"), exist_ok=True)
    output_name = os.path.join(output_folder,f"{ref_level}_VS_{first_level}",f"{ref_level}_VS_{first_level}_{operational_level}")
    fig.savefig(f"{output_name}_heatmap.svg", format="svg")
    fig.savefig(f"{output_name}_heatmap.png", format="png")
    return fig

def diff_exp_heatmap_all_conditions(result_df: pd.DataFrame, counts_df: pd.DataFrame, condition_dict: dict, output_folder: str, pvalue_threshold: float = 0.05, lfc_threshold: float = 1,operational_level: str = "genome"):
    if operational_level == "genome":
        significant_genes = result_df[result_df['padj'] < pvalue_threshold]["gene_id"]
        if list(significant_genes) == []:
            print("No significant genes found for the given thresholds. Top 30 will be chosen.")
            significant_genes = result_df.sort_values(by="padj",ascending=True).head(30)["gene_id"]
    elif operational_level == "transcriptome":
        significant_genes = result_df[result_df['padj'] < pvalue_threshold]["transcript_id"]
        if list(significant_genes) == []:
            print("No significant genes found for the given thresholds. Top 30 will be chosen.")
            significant_genes = result_df.sort_values(by="padj",ascending=True).head(30)["transcript_id"]
    counts_df_temp = counts_df.set_index("Name", inplace=False, drop=True)
    counts_df_filtered = pd.DataFrame(counts_df_temp[list(condition_dict.keys())])
    counts_df_filtered = counts_df_filtered[counts_df_filtered.index.isin(significant_genes)]
    if operational_level == "genome":
        counts_df_filtered = pd.merge(counts_df_filtered, result_df[["gene_id","gene_name"]], left_index=True, right_on="gene_id", how="left")
        counts_df_filtered.set_index("gene_name", inplace=True,drop=True)
        counts_df_filtered.drop(columns="gene_id", inplace=True)
    elif operational_level == "transcriptome":
        counts_df_filtered = pd.merge(counts_df_filtered, result_df[["transcript_id","transcript_name"]], left_index=True, right_on="transcript_id", how="left")
        counts_df_filtered.set_index("transcript_name", inplace=True, drop=True)
        counts_df_filtered.drop(columns="transcript_id", inplace=True)
    # Normalize counts for better visualization
    normalized_counts = np.log2(counts_df_filtered + 1)
    top_ids = normalized_counts.var(axis=1).nlargest(50).index
    normalized_counts = normalized_counts.loc[top_ids]
    normalized_counts.columns = counts_df_filtered.columns
    # Create a color palette for conditions
    cmap = plt.get_cmap("tab20c")
    condition_colors = {condition: idx for idx, condition in enumerate(set(condition_dict.values()))}
    col_colors = [cmap(condition_colors[condition_dict[sample]]) for sample in normalized_counts.columns]
    # Plot heatmap
    fig = sns.clustermap(normalized_counts,xticklabels=True, yticklabels=True, col_colors=col_colors, standard_scale=0)
    if not os.path.exists(os.path.join(output_folder,f"all_conditions")):
        os.makedirs(os.path.join(output_folder,f"all_conditions"), exist_ok=True)
    output_name = os.path.join(output_folder,f"all_conditions",f"all_conditions_{operational_level}")
    fig.savefig(f"{output_name}_heatmap_all_conditions.svg", format="svg")
    fig.savefig(f"{output_name}_heatmap_all_conditions.png", format="png")
    return fig

# Sample to sample plot funtion
def diff_exp_sample_to_sample_plot(counts_df: pd.DataFrame, output_folder: str, operational_level: str = "genome"):
    counts_df_temp = counts_df.set_index("Name", inplace=False, drop=True).dropna()
    log_counts = np.log2(counts_df_temp + 1)
    correlation_matrix = log_counts.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
    ax.set_title('Sample-to-Sample Correlation')
    if not os.path.exists(os.path.join(output_folder,f"all_conditions")):
        os.makedirs(os.path.join(output_folder,f"all_conditions"), exist_ok=True)
    output_name = os.path.join(output_folder,f"all_conditions",f"all_conditions_{operational_level}")
    fig.savefig(f"{output_name}_sample_correlation.svg", format="svg")
    fig.savefig(f"{output_name}_sample_correlation.png", format="png")
    return fig