import os
import logging
import pandas as pd
import numpy as np
from dmode.dmode import DmodE
from .cli_utils import generate_report_if_possible
from dmode.differential_expression_analysis import diff_exp_analysis,diff_exp_sample_to_sample_plot, diff_exp_volcano_plot,diff_exp_heatmap_all_conditions, diff_exp_ma_plot,diff_exp_heatmap_pairwise

logger = logging.getLogger(__name__)

def initialize_gene_expression_analysis(
        output_folder: str,
        reference_levels: str,
        
        metadata: str|None = None,
        data_files: list|None = None,
        conditions: list|None = None,
        samplenames: list|None = None
):
    """
    Initialize and preprocess data for differential gene expression analysis.

    This function sets up a `DmodE` object and performs the preprocessing required for 
    downstream differential gene expression analysis. It loads count data and condition 
    metadata either from a tab-separated metadata file or directly from user-provided data files 
    and condition labels. The output includes the preprocessed count matrix and the condition mapping.

    Parameters
    ----------
    

    Returns
    -------
    tuple
        A tuple containing:
        
        DmodE_object : DmodE
            The initialized `DmodE` analysis object containing loaded data and settings.
        counts_df : pandas.DataFrame
            The preprocessed gene expression count matrix used for downstream analysis.
        condition_dict : dict
            A dictionary mapping samples to experimental conditions.

    Raises
    ------
    ValueError
        If neither a metadata file nor lists of data files and conditions are provided.

    Notes
    -----
    - The function automatically prioritizes metadata-based input if both input types are provided.
    - Preprocessing includes consistency checks for sample names and reference levels.
    - The returned objects are suitable for immediate use in differential expression testing.
    - The function assumes that `DmodE` and its method `diff_gene_exp_preprocess_data`
      are available in the namespace.

    See Also
    --------
    DmodE.diff_gene_exp_preprocess_data : Preprocessing routine for differential gene expression.
    """
    DmodE_object = DmodE()
    if metadata != None:
        counts_df, condition_dict = DmodE_object.diff_gene_exp_preprocess_data(metadata = metadata, reference_levels= reference_levels, output_folder = output_folder)
    else:
        counts_df, condition_dict = DmodE_object.diff_gene_exp_preprocess_data(data_files = data_files, conditions = conditions, samplenames = samplenames, reference_levels= reference_levels, output_folder = output_folder)
    
    logger.info("Metadata")
    for data_file,condition,sample in zip(DmodE_object.diff_gene_exp_data_files,DmodE_object.diff_gene_exp_conditions,DmodE_object.diff_gene_exp_samplenames):
        print(f"\n###\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n###\n")
        
    return DmodE_object, counts_df, condition_dict

def differential_gene_expression_analysis(
        output_folder: str,
        gtf_file: str,
        reference_levels: str,
        
        metadata: str|None = None,
        data_files: list|None = None,
        conditions: list|None = None,
        samplenames: list|None = None,

        alpha:float = 0.01     
):
    """
    Perform differential gene expression analysis and generate visualization outputs.

    This function executes the full gene-level differential expression (DE) workflow.
    It initializes a `DmodE` object and preprocesses input data using 
    `initialize_gene_expression_analysis`. Pairwise comparisons are then performed 
    between all experimental conditions and specified reference levels. The function 
    produces differential expression statistics and a series of publication-quality 
    plots, including volcano plots, MA plots, and heatmaps.

    Parameters
    ----------
    metadata for feature count file
   

    Returns
    -------
    None
        The function saves all result tables and visualization plots to the specified
        `output_folder`. Intermediate data and the main `DmodE` object are not returned.

    Outputs
    -------
    For each condition-vs-reference comparison, the following are generated:

    - **Statistical results table** (`*_DE_results.tsv`)
        Contains log2 fold changes, p-values, adjusted p-values, and gene annotations.
    - **Volcano plot** (`*_volcano_plot.png`)
        Depicts significance versus log2 fold change for each gene.
    - **MA plot** (`*_MA_plot.png`)
        Shows average expression (A) versus log2 fold change (M) to visualize systematic trends.
    - **Heatmaps**
        * `*_pairwise_heatmap.png` — top DE genes between each condition pair.
        * `*_all_conditions_heatmap.png` — expression heatmap across all conditions.
    - **Sample-to-sample correlation plot** (`*_sample_correlation.png`)
        Displays pairwise expression correlations across samples.

    Raises
    ------
    ValueError
        If neither a metadata file nor lists of data files and conditions are provided.

    Notes
    -----
    - Pairwise DE comparisons are automatically generated between each experimental
      condition and every reference condition defined in `reference_levels`.
    - The function assumes the following helper functions are available:
      `initialize_gene_expression_analysis`, `diff_exp_analysis`,
      `diff_exp_volcano_plot`, `diff_exp_ma_plot`, 
      `diff_exp_heatmap_pairwise`, `diff_exp_heatmap_all_conditions`, and
      `diff_exp_sample_to_sample_plot`.
    - All figures are saved at 500 DPI for publication-quality resolution.
    - The `operational_level` is fixed to `"genome"` for gene-level analyses.

    """
    logger.info("Preprocessing differential gene expression analysis")
    # Create function-specific output folder
    output_folder = os.path.join(output_folder, "diff_gene_expression")
    os.makedirs(output_folder, exist_ok=True)
    DmodE_object, counts_df, condition_dict = initialize_gene_expression_analysis(output_folder=output_folder,reference_levels=reference_levels,metadata=metadata,data_files=data_files,conditions=conditions,samplenames=samplenames)
    conditions = list([str(key) for key in DmodE_object.diff_gene_exp_conditions])

    # Check if at least 2 samples per condition are provided, if not raise ValueError
    conditions_check = dict((x,list(condition_dict.values()).count(x)) for x in set(list(condition_dict.values())))
    print(conditions_check)
    for condition in conditions_check.keys():
        if conditions_check[condition] < 2:
            raise ValueError(f"At least 2 samples per condition are required for differential gene expression analysis! Condition '{condition}' has only {conditions_check[condition]} sample.")
    
    for reference in np.unique(reference_levels):
        for condition in np.unique(conditions):
            if condition != reference:
                logger.info(f"Comparison level: {condition} VS {reference}")
                result_df = diff_exp_analysis(counts_df = counts_df, ref_level = reference, first_level = condition, condition_dict=condition_dict, alpha = alpha, output_folder = output_folder, gtf_file=gtf_file, operational_level="genome") 
                result_df_temp = pd.DataFrame(result_df)
                logger.info("Volcano plot")
                diff_exp_volcano_plot(result_df = result_df_temp, output_folder = output_folder, pvalue_threshold = alpha, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "genome")
                logger.info("MA plot")
                diff_exp_ma_plot(result_df = result_df_temp, output_folder = output_folder, pvalue_threshold = alpha, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "genome")
                logger.info("Heatmap plots")
                diff_exp_heatmap_pairwise(result_df = result_df_temp, counts_df = counts_df, condition_dict = condition_dict, output_folder = output_folder, pvalue_threshold = alpha, lfc_threshold = 1, first_level = condition, ref_level = reference, operational_level = "genome")
                diff_exp_heatmap_all_conditions(result_df = result_df_temp, counts_df = counts_df, condition_dict = condition_dict, output_folder = output_folder, pvalue_threshold = alpha, lfc_threshold = 1,operational_level = "genome")
                logger.info("Sample to Sample plot")
                diff_exp_sample_to_sample_plot(counts_df = counts_df, output_folder = output_folder, operational_level = "genome")
    
    # Generate HTML report
    generate_report_if_possible(output_folder)
    logger.info("Done")