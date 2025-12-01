import os
import logging
from dmode.dmode import DmodE
from .config import BASE_MODIFICATION_TYPE_DICT
from .cli_utils import get_modification_codes, filter_dmode_data_by_modification, generate_report_if_possible
from dmode.base_stats import generate_PCA_Plot, generate_UMAP_plot,barplot_intersections_database, generate_modsite_barplot,generate_modification_distribution_plot,generate_modification_violin_plot,generate_sample_to_sample_correlation_plot

logger = logging.getLogger(__name__)

def gene_basic_statistics(
    output_folder: str,
    #gtf_file: str,

    metadata: str = None,
    data_files: list = None,
    conditions: list = None,
    samplenames: list = None,

    chromosome: str = None,
    minimum_coverage: int = 20,
    minimum_mod_frequency: float = 10,
    rmbase_database_file: list = None,
    modification: list = None
):
    """
    Compute and visualize fundamental statistics of gene-level RNA modification data.

    This function performs exploratory and descriptive analyses on differential gene
    modification data processed through the `DmodE` pipeline. It identifies all modification
    types present across samples and generates multiple statistical and visualization
    outputs, including PCA, UMAP, barplots, and violin plots for each detected modification
    type. Optionally, it compares modification sites with external databases.

    Parameters
    ----------
    

    Returns
    -------
    None
        The function saves all generated plots and results to the specified `output_folder`.
        No Python objects are returned.
    
    Workflow
    --------
    1. Preprocess modification data using `diff_gene_mod_fundamental_analysis`.
    2. Identify all unique modification types present across conditions and samples.
    3. For each detected modification type:
       - Generate PCA and UMAP plots for sample clustering.
       - Generate barplots and violin plots summarizing modification site distributions.
       - Visualize genomic modification distributions across conditions.
       - If RMBBase database paths are provided, compute overlaps between detected
         modifications and known modification sites via `barplot_intersections_database`.

    Raises
    ------
    ValueError
        If neither a metadata file nor explicit data file and condition lists are provided.

    Notes
    -----
    - The function dynamically detects all modification types (e.g., m6A, m5C, ψU) present
      in the dataset from the `modified base code` column.
    - RMBBase database comparisons require specifying recognized modification type labels
      (e.g., `"m6A"`, `"m5C"`, `"Um"`) mapped to internal base codes.
    """


    logger.info("Preprocessing basic statistics")
    
    # Create function-specific output folder
    output_folder = os.path.join(output_folder, "gene_basic_statistics")
    os.makedirs(output_folder, exist_ok=True)

    ###### PREPROCESS DATA ######
    if metadata!= None:
        DmodE_object = DmodE()
        DmodE_object.gene_mod_preprocess_data(
            metadata=metadata,
            coverage_filter=minimum_coverage,
            mod_freq_filter=minimum_mod_frequency,
            comparison=False
        )
    
        logger.info("Metadata\n")
        for data_file, condition, sample in zip(DmodE_object.basic_gene_mod_data_files,DmodE_object.basic_gene_mod_conditions, DmodE_object.basic_gene_mod_samplenames):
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
            
    elif data_files != None and conditions != None and samplenames != None:
        DmodE_object = DmodE()
        DmodE_object.gene_mod_preprocess_data(data_files=data_files,conditions=conditions,
                                              samplenames=samplenames,coverage_filter=minimum_coverage, mod_freq_filter=minimum_mod_frequency, 
                                              comparison=False)

        logger.info("Metadata\n")
        for data_file, condition, sample in zip(DmodE_object.basic_gene_mod_data_files,DmodE_object.basic_gene_mod_conditions, DmodE_object.basic_gene_mod_samplenames):
            logger.info(f"\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n")
        
        # Filter data by specified modification types if provided
        if modification.type() == list:
            modification_codes = []
            for mod_type in modification:
                if mod_type in BASE_MODIFICATION_TYPE_DICT:
                    modification_codes.append(BASE_MODIFICATION_TYPE_DICT[mod_type])
                else:
                    logger.warning(f"Warning: Unknown modification type '{mod_type}'. Available types: {list(BASE_MODIFICATION_TYPE_DICT.keys())}")
            if modification_codes:
                filter_dmode_data_by_modification(DmodE_object, modification_codes)

    else:
        logger.error("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
        raise ValueError("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")

    ##### CALCULATE BASIC STATISTICS #####

    logger.info("Calculate basic statistics")

    # Check if at least 2 samples per condition are provided, if not, skip UMAP and PCA Plot
    at_least_2_per_con = True
    for condition in DmodE_object.basic_gene_mod_dataframe_condition_dict.keys():
        if len(DmodE_object.basic_gene_mod_dataframe_condition_dict[condition].values()) == 1:
            at_least_2_per_con = False    
            logger.info("No sufficient samplesize for UMAP and PCA Plot - skip")
            break

    ### determine modification types to analyze based on user input or auto-detect
    possible_modifications = get_modification_codes(modification, DmodE_object)
    for possible_mod_code in possible_modifications:
        moddict_formatted = dict((v,k) for k,v in BASE_MODIFICATION_TYPE_DICT.items())
        mod = moddict_formatted[possible_mod_code]
        #Only create UMAP and PCA if there are at least 2 samples per condition
        if at_least_2_per_con:
            logger.info(f"PCA for {mod}")
            generate_PCA_Plot(processed_dataframes=DmodE_object.basic_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=output_folder,annotate_samples=False, operational_level="gene")
            logger.info(f"UMAP for {mod}")
            generate_UMAP_plot(processed_dataframes=DmodE_object.basic_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=output_folder,annotate_samples=False, operational_level="gene")
        logger.info(f"Barplot modification sites for {mod}")
        generate_modsite_barplot(processed_dataframes=DmodE_object.basic_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=output_folder, operational_level="gene")
        logger.info(f"Plot modification probablity distribution for {mod}")
        generate_modification_distribution_plot(processed_dataframes=DmodE_object.basic_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=output_folder, operational_level="gene")
        logger.info(f"Violin plot modification probability distribution {mod}")
        generate_modification_violin_plot(processed_dataframes=DmodE_object.basic_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=output_folder, operational_level="gene")
        logger.info(f"Sample to sample plot of modification sites for {mod}")
        generate_sample_to_sample_correlation_plot(processed_dataframes=DmodE_object.basic_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=output_folder, operational_level="gene")
        
        if rmbase_database_file != None:
            logger.info(f"Generate intersection plots of modification sites with RMBase data for {mod}")
            rmbase_database = {}
            for database_file in rmbase_database_file:
                database_split = database_file.split(":")
                modification_of_split = BASE_MODIFICATION_TYPE_DICT[database_split[0]]
                database_path_split = database_split[1]
                rmbase_database[modification_of_split] = database_path_split
            print(rmbase_database)
            barplot_intersections_database(processed_dataframes=DmodE_object.basic_gene_mod_dataframe_condition_dict,rmbase_database=rmbase_database,modification_code=possible_mod_code, output_folder=output_folder)    
    
    # Generate HTML report
    generate_report_if_possible(output_folder)

   
    

