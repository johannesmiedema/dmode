import os
import logging
import pandas as pd
import numpy as np
from dmode.dmode import DmodE
from .cli_utils import generate_report_if_possible, filter_dmode_data_by_modification
from .config import BASE_MODIFICATION_TYPE_DICT
from dmode.differential_expression_analysis import diff_exp_analysis,diff_exp_sample_to_sample_plot, diff_exp_volcano_plot,diff_exp_heatmap_all_conditions, diff_exp_ma_plot,diff_exp_heatmap_pairwise
from dmode.differential_modification_analysis import diff_gene_mod_cond_extraction,diff_gene_mod_cond_extract_significant_genes,diff_gene_mod_cond_extract_significant_positions, diff_gene_mod_cond_generate_volcano_plot_single_chr,diff_gene_mod_cond_generate_volcano_plots
from dmode.utility import gtf_to_df
from dmode.differential_expression_and_modification_analysis import gene_expression_vs_modification_differcence_scatterplot,expression_modification_correlation_scatterplot, plot_top50_genes_with_most_number_of_significant_modifications



logger = logging.getLogger(__name__)

def initialize_gene_expression_and_modification_analysis(
        output_folder: str,       
        reference_levels: str,
        
        metadata_count_file: str|None = None,
        metadata_modkit_file: str|None = None, 
        data_count_files:str|None = None,
        data_mod_bed_files: str|None = None,

        conditions: list|None = None,
        samplenames: list|None = None,
        minimum_coverage: int = 20,
        minimum_mod_frequency: float = 10,
        pvalue_correction: str = "SLIM",
        modification: list[str]|None = None
):
    """
    Initialize combined gene expression and modification analysis.

    This function prepares both gene expression and RNA modification data for
    integrated differential analysis using the `DmodE` framework. It preprocesses
    read count and modification datasets, extracts differential modification sites,
    and returns data structures required for downstream correlation or joint
    expression–modification studies.

    Input data can be provided either through metadata files (for both expression
    and modification datasets) or as explicit lists of file paths and condition
    labels.

    Parameters
    ----------
   
    Returns
    -------
    tuple
        A tuple containing:

        DmodE_object : DmodE
            The initialized analysis object containing both expression and
            modification data.
        counts_df : pandas.DataFrame
            A gene-level expression matrix for all samples.
        condition_dict : dict
            A dictionary mapping sample names to experimental conditions.

    Raises
    ------
    ValueError
        If neither metadata files nor explicit file and condition lists are provided.

    Workflow
    --------
    1. Initializes a `DmodE` object for managing both data types.
    2. Preprocesses gene expression data using `diff_gene_exp_preprocess_data`.
    3. Preprocesses modification data using `diff_gene_mod_preprocess_data`.
    4. Extracts differential modification sites via `diff_gene_mod_cond_extraction`.
    5. Returns the processed data structures for downstream analyses.

    Notes
    -----
    - If both metadata-based and direct file input modes are provided, the metadata
      files take precedence.
    - The function prepares the data for joint analyses, such as correlating
      expression changes with modification dynamics at the gene level.
    - Differential modification extraction is performed automatically during
      initialization to ensure the availability of processed results for subsequent
      analyses.

    """  
    DmodE_object = DmodE()
    
    # Validate input: require BOTH metadata files OR BOTH data file lists with conditions/samplenames
    has_metadata = metadata_modkit_file != None and metadata_count_file != None
    has_data_files = (data_count_files != None and data_mod_bed_files != None and 
                      conditions != None and samplenames != None)
    
    if not has_metadata and not has_data_files:
        logger.error(
            "Invalid input combination. You must provide EITHER:\n"
            "  1) Both --metadata_count_file AND --metadata_modkit_bed_file, OR\n"
            "  2) Both --data-count-files AND --data-mod-bed-files (with --conditions and --samplenames)"            
        )
        raise ValueError(
            "Invalid input combination. You must provide EITHER:\n"
            "  1) Both --metadata_count_file AND --metadata_modkit_bed_file, OR\n"
            "  2) Both --data-count-files AND --data-mod-bed-files (with --conditions and --samplenames)"
        )
    
    if has_metadata and has_data_files:
        logger.error(
            "Conflicting input: Cannot use both metadata files and explicit data file lists. "
            "Choose one input mode."            
        )
        raise ValueError(
            "Conflicting input: Cannot use both metadata files and explicit data file lists. "
            "Choose one input mode."
        )
    
    if has_metadata:
        
        counts_df, condition_dict = DmodE_object.diff_gene_exp_preprocess_data(metadata = metadata_count_file,reference_levels= reference_levels, output_folder = output_folder)
        DmodE_object.gene_mod_preprocess_data(metadata=metadata_modkit_file, reference_levels=reference_levels,coverage_filter=minimum_coverage, mod_freq_filter=minimum_mod_frequency)

        # Filter data by specified modification types if provided
        modification_codes = []
        if modification != None:
            for mod_type in modification:
                if mod_type in BASE_MODIFICATION_TYPE_DICT:
                    modification_codes.append(BASE_MODIFICATION_TYPE_DICT[mod_type])
                else:
                    logger.warning(f"Warning: Unknown modification type '{mod_type}'. Available types: {list(BASE_MODIFICATION_TYPE_DICT.keys())}")
            if modification_codes:
                filter_dmode_data_by_modification(DmodE_object, modification_codes)

        # Continue with differential modification analysis and extraction
        diff_gene_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=output_folder,correction_method=pvalue_correction)

    elif has_data_files:
        counts_df, condition_dict = DmodE_object.diff_gene_exp_preprocess_data(data_files = data_count_files, conditions = conditions, samplenames = samplenames, reference_levels= reference_levels, output_folder = output_folder)
        DmodE_object.gene_mod_preprocess_data(data_files=data_mod_bed_files,conditions=conditions,samplenames=samplenames,reference_levels=reference_levels,coverage_filter=minimum_coverage, mod_freq_filter=minimum_mod_frequency)

        # Filter data by specified modification types if provided
        modification_codes = []
        if modification != None:
            for mod_type in modification:
                if mod_type in BASE_MODIFICATION_TYPE_DICT:
                    modification_codes.append(BASE_MODIFICATION_TYPE_DICT[mod_type])
                else:
                    logger.warning(f"Unknown modification type '{mod_type}'. Available types: {list(BASE_MODIFICATION_TYPE_DICT.keys())}")
            if modification_codes:
                filter_dmode_data_by_modification(DmodE_object, modification_codes)     

        #Continue with differential modification analysis and extraction
        diff_gene_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=output_folder,correction_method=pvalue_correction)
    logger.info("Metadata gene modification\n")
    for data_file, condition, sample in zip(DmodE_object.diff_gene_mod_data_files,DmodE_object.diff_gene_mod_conditions, DmodE_object.diff_gene_mod_samplenames):
        logger.info(f"\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n")
    logger.info("Metadata gene expression\n")
    for data_file,condition,sample in zip(DmodE_object.diff_gene_exp_data_files,DmodE_object.diff_gene_exp_conditions,DmodE_object.diff_gene_exp_samplenames):
        logger.info(f"File: {data_file}\\nCondition: {condition}\\nSample: {sample}\\n")
    return DmodE_object, counts_df, condition_dict


def gene_expression_and_modification_analysis(
        output_folder: str,       
        gtf_file: str,
        reference_levels: str,
        
        metadata_count_file: str|None = None,
        metadata_modkit_bed_file: str|None = None, 
        data_count_files:str|None = None,
        data_mod_bed_files: str|None = None,

        conditions: list|None = None,
        samplenames: list|None = None,
        alpha_modification:float = 0.01,
        alpha_expression: float = 0.01,
        chrom: str|None = None,
        minimum_coverage: int = 20,
        minimum_mod_frequency: float = 10,
        pvalue_correction: str = "SLIM",
        modification: list[str]|None = None
):
    """
    Perform integrated differential gene expression and RNA modification analysis.

    This function executes the full workflow for joint differential analysis of 
    gene expression and RNA modification data across experimental conditions. It 
    initializes the analysis using `initialize_gene_expression_and_modification_analysis()`,
    generates differential modification volcano plots, extracts and annotates significant
    modification sites, performs differential gene expression testing, and integrates both
    result types into combined correlation and visualization outputs.

    The analysis supports both metadata-driven and direct file-based modes of input.

    Parameters
    ----------
    

    Workflow
    --------
    1. **Initialization** — Calls 
       `initialize_gene_expression_and_modification_analysis()` 
       to preprocess count and modification data.
    2. **Modification Analysis**
       - Generates volcano plots of differential modification per condition comparison.
       - Extracts significant modification sites by condition and chromosome.
       - Annotates sites with gene identifiers using a GTF file.
    3. **Expression Analysis**
       - Performs differential expression analysis for each pairwise comparison.
       - Generates volcano, MA, and heatmap plots for expression data.
       - Creates sample-to-sample correlation plots.
    4. **Integration**
       - Loads generated per-comparison result files.
       - Merges modification, expression, and gene annotation data.
       - Generates combined scatterplots showing expression vs. modification differences.
       - Computes correlation and regression plots where possible.

    Returns
    -------
    None
        Results are written to the specified output folder, including:

        - Volcano and MA plots for both expression and modification analyses.
        - Gene-level heatmaps across conditions.
        - Annotated tables of significant modification sites.
        - Correlation scatterplots comparing gene expression and modification changes.

    Raises
    ------
    ValueError
        If neither metadata files nor explicit file paths and conditions are provided.
    FileNotFoundError
        If required differential analysis output files are missing in the output directory.

    Notes
    -----
    - Each condition pair is processed independently to produce both expression and 
      modification differential results.
    - Chromosome-specific analyses can be restricted using `--chrom <chromosome>`.
    - Integrated correlation analyses require both differential expression and 
      modification results to be successfully generated.

    See Also
    --------
    initialize_gene_expression_and_modification_analysis : Prepares inputs for this workflow.
    diff_gene_mod_cond_generate_volcano_plot_single_chr : Generates single-chromosome volcano plots.
    diff_gene_mod_cond_extract_significant_positions : Extracts significantly modified sites.
    diff_exp_analysis : Performs differential expression testing.
    expression_modification_correlation_scatterplot : Computes and plots gene-level correlations.
    gene_expression_vs_modification_differcence_scatterplot : Visualizes paired expression-modification changes.
    """
    logger.info("Preprocessing combined differential gene expression and modification analysis between conditions")
    # Create function-specific output folder
    output_folder = os.path.join(output_folder, "diff_gene_expression_and_modification")
    os.makedirs(output_folder, exist_ok=True)
    
    DmodE_object, counts_df, condition_dict = initialize_gene_expression_and_modification_analysis(output_folder= output_folder,       
        reference_levels = reference_levels,metadata_count_file= metadata_count_file,metadata_modkit_file = metadata_modkit_bed_file, 
        data_count_files = data_count_files,data_mod_bed_files = data_mod_bed_files,conditions= conditions,
        samplenames= samplenames,minimum_coverage=minimum_coverage,minimum_mod_frequency=minimum_mod_frequency,
        pvalue_correction = pvalue_correction,modification = modification)

    # Check if at least 2 samples per condition are provided, if not, skip UMAP and PCA Plot
    at_least_2_per_con = True
    for condition in DmodE_object.diff_gene_mod_dataframe_condition_dict.keys():
        if len(DmodE_object.diff_gene_mod_dataframe_condition_dict[condition].values()) == 1:
            raise ValueError(f"You must provide at least 2 samples per condition to run the differential gene expression analysis! Condition '{condition}' has only 1 sample.")
    

    logger.info("Volcano plot differential gene modification")
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        if chrom == None:
            fig1 = diff_gene_mod_cond_generate_volcano_plot_single_chr(
                "", DmodE_object.diff_gene_mod_comparisons_dict[comparison], alpha=alpha_modification
            )
            fig2 = diff_gene_mod_cond_generate_volcano_plots(
                DmodE_object.diff_gene_mod_chr_names,
                DmodE_object.diff_gene_mod_comparisons_dict[comparison],
                alpha=alpha_modification,
            )

            if output_folder != None:
                os.makedirs(output_folder, exist_ok=True)
                os.makedirs(f"{output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{output_folder}/{comparison}/{comparison}_all_chromosomes_in_one_volcano_plot.png", dpi=500
                )
                fig2.savefig(
                    f"{output_folder}/{comparison}/{comparison}_all_chromosomes_grid_volcano_plot.png"
                )
        else:
            fig1 = diff_gene_mod_cond_generate_volcano_plot_single_chr(
                chrom, DmodE_object.diff_gene_mod_comparisons_dict[comparison], alpha=alpha_modification
            )
            if output_folder != None:
                os.makedirs(output_folder, exist_ok=True)
                os.makedirs(f"{output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{output_folder}/{comparison}/{chrom}_{comparison}_volcano_plot.png",dpi=500
                )
    logger.info("Collect significant differentially modified positions")
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        if chrom == None:
            diff_gene_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=alpha_modification,
                chr="",
                output_folder=output_folder,
            )
        else:
            diff_gene_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=alpha_modification,
                chr=chrom,
                output_folder=output_folder,
            )
    logger.info("Associate gene ids to significant differentially modified positions")
    gtf_df = gtf_to_df(gtf_file)
    gtf_df = gtf_df[gtf_df['feature'] == 'gene']   
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        diff_gene_mod_cond_extract_significant_genes(
            dmode_obj=DmodE_object,
            gtf_df=pd.DataFrame(gtf_df),
            ref_level=reference_level,
            cond_level=cond_level,
            alpha=alpha_modification,
            genes_only=True,
            output_folder=output_folder,
        )
    
    conditions = list([str(key) for key in DmodE_object.diff_gene_exp_conditions])
    for reference in np.unique(reference_levels):
        for condition in np.unique(conditions):
            if condition != reference:
                logger.info(f"Comparison level: {reference} VS {condition}")
                result_df = diff_exp_analysis(counts_df = counts_df, ref_level = reference, first_level = condition, condition_dict=condition_dict, alpha = alpha_expression, output_folder = output_folder, gtf_file=gtf_file, operational_level="genome") 
                result_df_temp = pd.DataFrame(result_df)
                logger.info("Volcano plot differential gene expression")
                diff_exp_volcano_plot(result_df = result_df_temp, output_folder = output_folder, pvalue_threshold =alpha_expression, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "genome")
                logger.info("MA plot differential gene expression")
                diff_exp_ma_plot(result_df = result_df_temp, output_folder = output_folder, pvalue_threshold = alpha_expression, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "genome")
                logger.info("Heatmap differential gene expression")
                diff_exp_heatmap_pairwise(result_df = result_df_temp, counts_df = counts_df, condition_dict = condition_dict, output_folder = output_folder, pvalue_threshold = alpha_expression, lfc_threshold = 1, first_level = condition, ref_level = reference, operational_level = "genome")
                diff_exp_heatmap_all_conditions(result_df = result_df_temp, counts_df = counts_df, condition_dict = condition_dict, output_folder = output_folder, pvalue_threshold = alpha_expression, lfc_threshold = 1,operational_level = "genome")
                logger.info("Sample to sample plot differential gene expression")
                diff_exp_sample_to_sample_plot(counts_df = counts_df, output_folder = output_folder, operational_level = "genome")
    
    comparison_dirs = [d for d in os.listdir(output_folder) if os.path.isdir(os.path.join(output_folder, d)) and '_VS_' in d]
    if not comparison_dirs:
        logger.error(f"[ERROR] No subdirectories with gene expression / modification testing from dmode found in {output_folder}.")
        logger.error("Please run differential gene expression and modification analysis first!")
        return
    comparison_data = {}
    for comp_dir in comparison_dirs:
        comp_path = os.path.join(output_folder, comp_dir)
        mod_file = os.path.join(comp_path, f"{comp_dir}_diff_gene_mod.tsv")
        annotation_file = os.path.join(comp_path, f"{comp_dir}_diff_gene_mod_genes.tsv")
        exp_file = os.path.join(comp_path, f"{comp_dir}_genome_diff_expression_results.tsv")
        mod_df = None
        exp_df = None
        if not os.path.exists(mod_file):
            logger.error(f"[ERROR] No Modification Analysis file found in {comp_dir}")
        else:
            mod_df = pd.read_csv(mod_file, sep='\t')
        if not os.path.exists(exp_file):
            logger.error(f"[ERROR] No differential Gene Expression file found in {comp_dir}")
        else:
            exp_df = pd.read_csv(exp_file, sep='\t')
        if not os.path.exists(annotation_file):
            logger.error(f"[ERROR] No annotatet modification sites file found in {comp_dir}")
        else:
            annotation_df = pd.read_csv(annotation_file, sep='\t')    
        comparison_data = {'modification': mod_df, 'expression': exp_df, 'annotation': annotation_df}
        if mod_df is not None and exp_df is not None:
            logger.info(f"Eruption plot")
            gene_expression_vs_modification_differcence_scatterplot(comparison_data, output_folder, operational_level="genome")
            try:
                logger.info("Eruption plot with expression/modification correlations")
                expression_modification_correlation_scatterplot(comparison_data, output_folder, operational_level="genome")
            except ValueError:
                logger.error("Regression scatterplot could not be calculated from the data.")
                pass
            try:
                logger.info("Top 50 genes with most number of dignificant differential modification sites")
                plot_top50_genes_with_most_number_of_significant_modifications(comparison_data, output_folder, operational_level="genome")
            except ValueError:
                logger.error("Top 50 genes plot could not be calculated from the data.")
                pass
    
    # Generate HTML report
    generate_report_if_possible(output_folder)

    logger.info("Done")
    