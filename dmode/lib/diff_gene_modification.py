import os
import logging
import pandas as pd
from dmode.dmode import DmodE
from .config import BASE_MODIFICATION_TYPE_DICT
from .cli_utils import filter_dmode_data_by_modification,generate_report_if_possible
from dmode.differential_modification_analysis import diff_gene_mod_cond_extraction,diff_gene_mod_cond_extract_significant_genes,diff_gene_mod_cond_extract_significant_positions, diff_gene_mod_cond_generate_volcano_plot_single_chr,diff_gene_mod_cond_generate_volcano_plots
from dmode.utility import gtf_to_df

logger = logging.getLogger(__name__)

def diff_gene_mod_fundamental_analysis(
        output_folder: str,
        reference_levels: str,
        
        metadata: str|None = None,
        data_files: list|None = None,
        conditions: list|None = None,
        samplenames: list|None = None,
        

        minimum_coverage: int = 20,
        minimum_mod_frequency: float = 10,
        modification: list|None = None,
        pvalue_correction : str = "SLIM"       
):
    """
    Perform differential gene modification analysis based on input metadata or explicit data files.

    This function initializes a `DmodE` analysis object, preprocesses the input data according to
    the specified filters, and then performs condition-based differential modification extraction.
    The user can either provide a metadata file describing samples and conditions, or directly
    supply lists of data files and corresponding condition labels.

    Parameters
    ----------


    Returns
    -------
    DmodE
        The `DmodE` object containing preprocessed data and results of the differential
        modification analysis.

    Raises
    ------
    ValueError
        If neither a metadata file nor data files with conditions are provided.

    Notes
    -----
    - The function assumes that `DmodE` and `diff_gene_mod_cond_extraction` are available in the namespace.
    - When both `metadata` and `data_files` are provided, the metadata input is prioritized.
    """
    if metadata != None:
        DmodE_object = DmodE()
        DmodE_object.gene_mod_preprocess_data(metadata=metadata, reference_levels=reference_levels,coverage_filter=minimum_coverage, mod_freq_filter=minimum_mod_frequency)
        logger.info("Metadata\n")
        for data_file, condition, sample in zip(DmodE_object.diff_gene_mod_data_files,DmodE_object.diff_gene_mod_conditions, DmodE_object.diff_gene_mod_samplenames):
            logger.info(f"\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n")
        


        # Filter data by specified modification types if provided
        if modification != None:
            modification_codes = []
            for mod_type in modification:
                if mod_type in BASE_MODIFICATION_TYPE_DICT:
                    modification_codes.append(BASE_MODIFICATION_TYPE_DICT[mod_type])
                else:
                    logger.warning(f"Warning: Unknown modification type '{mod_type}'. Available types: {list(BASE_MODIFICATION_TYPE_DICT.keys())}")
            if modification_codes:
                filter_dmode_data_by_modification(DmodE_object, modification_codes)
        diff_gene_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=output_folder,correction_method=pvalue_correction)

    elif data_files != None and conditions != None and samplenames != None:
        DmodE_object = DmodE()
        DmodE_object.gene_mod_preprocess_data(data_files=data_files,conditions=conditions,samplenames=samplenames,reference_levels=reference_levels,coverage_filter=minimum_coverage, mod_freq_filter=minimum_mod_frequency)

        logger.info("Metadata\n")
        for data_file, condition, sample in zip(DmodE_object.diff_gene_mod_data_files,DmodE_object.diff_gene_mod_conditions, DmodE_object.diff_gene_mod_samplenames):
            logger.info(f"\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n")
        
        # Filter data by specified modification types if provided
        if modification != None:
            modification_codes = []
            for mod_type in modification:
                if mod_type in BASE_MODIFICATION_TYPE_DICT:
                    modification_codes.append(BASE_MODIFICATION_TYPE_DICT[mod_type])
                else:
                    logger.warning(f"Warning: Unknown modification type '{mod_type}'. Available types: {list(BASE_MODIFICATION_TYPE_DICT.keys())}")
            if modification_codes:
                filter_dmode_data_by_modification(DmodE_object, modification_codes)

        diff_gene_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=output_folder,correction_method=pvalue_correction)

    else:
        logger.error("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
        raise ValueError("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
    return DmodE_object



def differential_gene_modification_condition_comparison(
        output_folder: str,
        gtf_file: str,
        reference_levels: str,
        
        metadata: str|None = None,
        data_files: list|None = None,
        conditions: list|None = None,
        samplenames: list|None = None,
        

        minimum_coverage: int = 20,
        minimum_mod_frequency: float = 10,
        modification: list|None = None,
        pvalue_correction : str = "SLIM",   
        chrom: str|None = None,
        alpha:float = 0.01

):
    """
    Perform a full differential gene modification analysis and generate visual and tabular outputs.

    This function runs the complete pipeline for identifying and visualizing differentially modified
    positions between experimental conditions. It first executes the fundamental analysis using 
    `diff_gene_mod_fundamental_analysis`, then produces volcano plots, extracts statistically 
    significant modification sites, and maps them to annotated genes based on a provided GTF file.

    Parameters
    ---------- 
   

    Returns
    -------
    None
        The function saves all output plots and tables to disk within the specified
        `output_folder`. The main analysis object (`DmodE_object`) is generated internally
        but not returned.

    Outputs
    -------
    - Volcano plots for each condition comparison:
        * Combined across all chromosomes
        * Individual plots per chromosome (if specified)
    - Tables of significantly differentially modified positions
    - Gene-level annotation of significant modification sites

    Raises
    ------
    ValueError
        If required input arguments for `diff_gene_mod_fundamental_analysis` are missing.

    Notes
    -----
    - Volcano plots are saved at 500 DPI for publication-quality resolution.
    - The function assumes that the following functions are available in the namespace:
      `diff_gene_mod_fundamental_analysis`, 
      `diff_gene_mod_cond_generate_volcano_plot_single_chr`, 
      `diff_gene_mod_cond_generate_volcano_plots`, 
      `diff_gene_mod_cond_extract_significant_positions`, 
      `diff_gene_mod_cond_extract_significant_genes`, and `gtf_to_df`.
    - Directory structure is automatically created if missing.
    """
    # Create function-specific output folder
    logger.info("Preprocessing for differential gene modification analysis")
    output_folder = os.path.join(output_folder, "diff_gene_modification")
    os.makedirs(output_folder, exist_ok=True)
    DmodE_object = diff_gene_mod_fundamental_analysis(output_folder=output_folder,reference_levels=reference_levels,metadata=metadata,
                                                      data_files=data_files,conditions=conditions,samplenames=samplenames,minimum_coverage=minimum_coverage,
                                                      minimum_mod_frequency=minimum_mod_frequency,modification=modification,pvalue_correction=pvalue_correction)
    

    logger.info("Generate volcano plots")
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        if chrom == None:
            logger.info("Volcano plots")
            fig1 = diff_gene_mod_cond_generate_volcano_plot_single_chr(
                "", DmodE_object.diff_gene_mod_comparisons_dict[comparison], alpha=alpha
            )
            fig2 = diff_gene_mod_cond_generate_volcano_plots(
                DmodE_object.diff_gene_mod_chr_names,
                DmodE_object.diff_gene_mod_comparisons_dict[comparison],
                alpha=alpha,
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
                chrom, DmodE_object.diff_gene_mod_comparisons_dict[comparison], alpha=alpha
            )
            if output_folder != None:
                os.makedirs(output_folder, exist_ok=True)
                os.makedirs(f"{output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{output_folder}/{comparison}/{chrom}_{comparison}_volcano_plot.png", dpi=500
                )
    logger.info("Collect significant differentially modified positions")
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        cond_level = comparison.split("_VS_")[0]
        reference_level = comparison.split("_VS_")[1]
        if chrom == None:
            diff_gene_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=alpha,
                chr="",
                output_folder=output_folder,
            )
        else:
            diff_gene_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=alpha,
                chr=chrom,
                output_folder=output_folder,
            )
    logger.info("Associate gene ids to significant differentially modified positions")
    logger.info(f"Chosen GTF filepath: {gtf_file}")
    gtf_df = gtf_to_df(gtf_file)
    gtf_df = gtf_df[gtf_df['feature'] == 'gene']   
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        cond_level = comparison.split("_VS_")[0]
        reference_level = comparison.split("_VS_")[1]
        diff_gene_mod_cond_extract_significant_genes(
            dmode_obj=DmodE_object,
            gtf_df=pd.DataFrame(gtf_df),
            ref_level=reference_level,
            cond_level=cond_level,
            alpha=alpha,
            genes_only=True,
            output_folder=output_folder,
        )
    
    # Generate HTML report
    generate_report_if_possible(output_folder)
    logger.info("Done")