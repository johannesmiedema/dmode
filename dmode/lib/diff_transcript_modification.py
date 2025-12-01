import os
import logging
import pandas as pd
from dmode.dmode import DmodE
from .config import BASE_MODIFICATION_TYPE_DICT
from .cli_utils import filter_dmode_data_by_modification,generate_report_if_possible
from dmode.differential_modification_analysis import diff_transcript_mod_cond_extraction,diff_transcript_mod_cond_extract_significant_transcripts,diff_transcript_mod_cond_extract_significant_positions, diff_transcript_mod_cond_generate_volcano_plot_single_chr
from dmode.utility import gtf_to_df

logger = logging.getLogger(__name__)

def diff_transcript_mod_fundamental_analysis(
        output_folder: str,
        reference_levels: str,
        
        metadata: str = None,
        data_files: list = None,
        conditions: list = None,
        samplenames: list = None,
        

        minimum_coverage: int = 20,
        minimum_mod_frequency: float = 10,
        modification: list = None,
        pvalue_correction : str = "SLIM" 
):
    """
    Perform fundamental differential transcript modification analysis.

    This function initializes a `DmodE` object and conducts the core preprocessing and 
    statistical analysis required to identify differentially modified transcript positions 
    between experimental conditions. Input can be provided either through a metadata file 
    describing samples and conditions or directly via lists of data files and condition labels.

    Parameters
    ----------
    

    Returns
    -------
    DmodE
        A fully initialized `DmodE` object containing preprocessed transcript-level data
        and results from the differential modification analysis.

    Raises
    ------
    ValueError
        If neither a metadata file nor lists of data files and conditions are provided.

    Notes
    -----
    - When both `metadata` and explicit file inputs are given, the metadata input is prioritized.
    - The function depends on the presence of the following functions in the namespace:
      `DmodE`, `diff_transcript_mod_cond_extraction`.
    - This function only performs the core extraction and statistical testing;
      visualization and downstream annotation steps should be handled separately.
    """
    
    if metadata != None:
        DmodE_object = DmodE()
        DmodE_object.transcript_mod_preprocess_data(metadata=metadata, reference_levels=reference_levels,coverage_filter=minimum_coverage, mod_freq_filter=minimum_mod_frequency)


        logger.info("Metadata\n")
        for data_file,condition,sample in zip(DmodE_object.diff_transcript_mod_data_files,DmodE_object.diff_transcript_mod_conditions,DmodE_object.diff_transcript_mod_samplenames):
            print(f"\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n")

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

        diff_transcript_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=output_folder,correction_method=pvalue_correction)

    
    elif data_files != None and conditions != None:
        DmodE_object = DmodE()
        DmodE_object.transcript_mod_preprocess_data(data_files=data_files,conditions=conditions,samplenames=samplenames, reference_levels=reference_levels,coverage_filter=minimum_coverage, mod_freq_filter=minimum_mod_frequency)

        logger.info("Metadata\n")
        for data_file,condition,sample in zip(DmodE_object.diff_transcript_mod_data_files,DmodE_object.diff_transcript_mod_conditions,DmodE_object.diff_transcript_mod_samplenames):
            print(f"\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n")
    
    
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

        diff_transcript_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=output_folder,correction_method=pvalue_correction)
        
    else:
        raise ValueError("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
    return DmodE_object







def differential_transcript_modification_condition_comparison(
        output_folder: str,
        gtf_file: str,
        reference_levels: str,
        
        metadata: str = None,
        data_files: list = None,
        conditions: list = None,
        samplenames: list = None,
        

        minimum_coverage: int = 20,
        minimum_mod_frequency: float = 10,
        modification: list = None,
        pvalue_correction : str = "SLIM",   
        chrom: str = None,
        alpha:float = 0.01
):
    """
    Perform differential transcript modification analysis and generate visual and tabular outputs.

    This function executes the complete transcript-level differential modification workflow.
    It performs preprocessing and statistical analysis using `diff_transcript_mod_fundamental_analysis`,
    generates volcano plots for each condition comparison, extracts significantly modified transcript positions,
    and associates them with annotated transcripts based on a provided GTF file.

    Parameters
    ----------
     
    Returns
    -------
    None
        The function saves all output plots and result tables to the specified `output_folder`.
        The main analysis object (`DmodE_object`) is generated internally but not returned.

    Outputs
    -------
    - Volcano plots for each condition comparison:
        * Combined plot across all transcripts (if `chrom` is empty)
    - Tables of significantly differentially modified transcript positions
    - Transcript-level annotation of significant modification sites

    Raises
    ------
    ValueError
        If required input arguments for `diff_transcript_mod_fundamental_analysis` are missing.

    Notes
    -----
    - Volcano plots are saved at 500 DPI to ensure publication-quality resolution.
    - The following functions are assumed to exist in the namespace:
      `diff_transcript_mod_fundamental_analysis`,
      `diff_transcript_mod_cond_generate_volcano_plot_single_chr`,
      `diff_transcript_mod_cond_extract_significant_positions`,
      `diff_transcript_mod_cond_extract_significant_transcripts`, and `gtf_to_df`.
    - The function automatically creates output directories if they do not exist.
    """
    # Create function-specific output folder
    logger.info("Preprocessing for differential transcript modification analysis")
    output_folder = os.path.join(output_folder, "diff_transcript_modification")
    os.makedirs(output_folder, exist_ok=True)
    
    DmodE_object = diff_transcript_mod_fundamental_analysis(output_folder=output_folder,reference_levels=reference_levels,metadata=metadata,
                                                      data_files=data_files,conditions=conditions,samplenames=samplenames,minimum_coverage=minimum_coverage,
                                                      minimum_mod_frequency=minimum_mod_frequency,modification=modification,pvalue_correction=pvalue_correction)
    
    logger.info("Generate volcano plots")
    for comparison in DmodE_object.diff_transcript_mod_comparisons_dict:
        if chrom == None:
            fig1 = diff_transcript_mod_cond_generate_volcano_plot_single_chr(
                "", DmodE_object.diff_transcript_mod_comparisons_dict[comparison], alpha=alpha
            )
            if output_folder != None:
                os.makedirs(output_folder, exist_ok=True)
                os.makedirs(f"{output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{output_folder}/{comparison}/{comparison}_all_transcripts_in_one_volcano_plot.png", dpi=500
                )
    logger.info("Collect significant differentially modified positions")
    for comparison in DmodE_object.diff_transcript_mod_comparisons_dict:
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        if chrom == None:
            diff_transcript_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=alpha,
                chr="",
                output_folder=output_folder,
            )
        else:
            diff_transcript_mod_cond_extract_significant_positions(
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
    gtf_df = gtf_df[gtf_df['feature'] == 'transcript'] 
    for comparison in DmodE_object.diff_transcript_mod_comparisons_dict:
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        print("DEBUG ", DmodE_object)
        diff_transcript_mod_cond_extract_significant_transcripts(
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