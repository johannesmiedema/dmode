import logging
import numpy as np
import pandas as pd
import os
from dmode.dmode import DmodE
from .config import BASE_MODIFICATION_TYPE_DICT
from .cli_utils import get_modification_codes, filter_dmode_data_by_modification, generate_report_if_possible
from dmode.metagene_plot import metagene_body_coverage,prepare_gene_body_coverage

logger = logging.getLogger(__name__)

def metagene_plot(
    output_folder: str,
    gtf_file: str,

    metadata: str = None,
    data_files: list = None,
    conditions: list = None,
    samplenames: list = None,

    minimum_coverage: int = 20,
    minimum_mod_frequency: float = 10,
    modification: list = None,
    metagene_min_coverage:int = 3
    ):
    """ plot smth"""

    logger.info("Preprocessing Metagene analysis")

    # Create function-specific output folder
    output_folder = os.path.join(output_folder, "metagene_plot")
    os.makedirs(output_folder, exist_ok=True)
    
    ###### PREPROCESS DATA ######
    
    if metadata != None:
        DmodE_object = DmodE()
        DmodE_object.gene_mod_preprocess_data(metadata=metadata,coverage_filter=minimum_coverage, mod_freq_filter=minimum_mod_frequency, comparison=False)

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
        DmodE_object.gene_mod_preprocess_data(data_files=data_files,conditions=conditions,samplenames=samplenames,coverage_filter=minimum_coverage, mod_freq_filter=minimum_mod_frequency, comparison=False)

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

    else:
        logger.error("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
        raise ValueError("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
    
    ##### CALCULATE METAGENE COVERAGE #####
        
    possible_modifications = get_modification_codes(modification, DmodE_object)
    logger.info("Preparation of gene body analysis")
    gtf_df, gene_body_df = prepare_gene_body_coverage(gtf_file=gtf_file)
    
    logger.info("Metagene coverage plot and stacked barplots modification quantification (5'UTR, CDS, 3'UTR)")
    for possible_mod_code in np.unique(possible_modifications):
        if metadata != None:
            data_files = list(pd.read_csv(metadata, sep="\t", header=0)["File"])
            conditions = list(
                pd.read_csv(metadata, sep="\t", header=0)["Condition"]
            )
            conditions = [str(i) for i in conditions]
            samplenames = list(
                pd.read_csv(metadata, sep="\t", header=0)["Sample"]
            )
            samplenames = [str(i) for i in samplenames]
            metagene_body_coverage(gtf_df = gtf_df, gene_body_df = gene_body_df, data_files=data_files, conditions=conditions, samplenames=samplenames, normalization="max", coverage_filter=metagene_min_coverage, mod_type=possible_mod_code, gene_id="", output_folder=output_folder)
            
        else:
            metagene_body_coverage(gtf_df = gtf_df, gene_body_df = gene_body_df, data_files=data_files, conditions=conditions, samplenames=samplenames, normalization="max", coverage_filter=metagene_min_coverage, mod_type=possible_mod_code, gene_id="", output_folder=output_folder)

    # Generate HTML report
    generate_report_if_possible(output_folder)