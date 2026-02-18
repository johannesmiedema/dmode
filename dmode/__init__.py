from .lib.diff_gene_expression import differential_gene_expression_analysis
from .lib.diff_gene_expression_and_modification import gene_expression_and_modification_analysis
from .lib.diff_gene_modification import differential_gene_modification_condition_comparison
from .lib.diff_transcript_expression import differential_transcript_expression_analysis
from .lib.diff_transcript_modification import differential_transcript_modification_condition_comparison
from .lib.diff_transcript_expression_and_modification import transcript_expression_and_modification_analysis
from .lib.gene_basic_statistics import gene_basic_statistics
from .lib.metagene_plot import metagene_plot
from .lib.transcript_basic_statistics import transcript_basic_statistics


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import ttest_ind, fisher_exact, hypergeom
import numpy as np
from math import log, exp, isinf
import statsmodels.api as sm
from scipy.stats import f, chi2, rankdata
from tqdm import tqdm
import os
import argparse
from dmode.differential_modification_analysis import (diff_gene_mod_cond_extract_significant_positions,
                                                    diff_gene_mod_cond_extract_significant_genes,
                                                    diff_gene_mod_cond_generate_volcano_plots,
                                                    diff_gene_mod_cond_generate_volcano_plot_single_chr,
                                                    diff_gene_mod_cond_extraction,
                                                    diff_transcript_mod_cond_extract_significant_positions,
                                                    diff_transcript_mod_cond_extract_significant_transcripts,
                                                    diff_transcript_mod_cond_generate_volcano_plot_single_chr,
                                                    diff_transcript_mod_cond_extraction,
                                                    logReg,
                                                    SLIMfunc,
                                                    benjamini_hochberg,
                                                    fisher_exact_test,
                                                    
)
from dmode.differential_expression_analysis import (merge_single_sample_feature_count_tables,
                                                    merge_single_sample_salmon_count_tables,
                                                    prepare_deseq_dataset,
                                                    diff_exp_analysis,
                                                    diff_exp_volcano_plot,
                                                    diff_exp_heatmap_all_conditions,
                                                    diff_exp_ma_plot,
                                                    diff_exp_heatmap_pairwise,
                                                    diff_exp_sample_to_sample_plot
)

from dmode.base_stats import (generate_PCA_Plot,
                              generate_UMAP_plot,
                              generate_modsite_barplot,
                              generate_modification_distribution_plot,
                              generate_modification_violin_plot,
                              generate_sample_to_sample_correlation_plot,
                              barplot_intersections_database)

from dmode.metagene_plot import (prepare_gene_body_coverage,
                                 metagene_body_coverage)
#from dmode.QC import (generate_numberofreads_barplot
#)

from dmode.differential_expression_and_modification_analysis import (
    gene_expression_vs_modification_differcence_scatterplot,
    expression_modification_correlation_scatterplot,
    plot_top50_genes_with_most_number_of_significant_modifications)
from dmode.utility import convert_bed_to_df, gtf_to_df
from dmode.dmode import DmodE


__all__ = [differential_gene_expression_analysis, gene_expression_and_modification_analysis, differential_gene_modification_condition_comparison, 
           differential_transcript_expression_analysis, differential_transcript_modification_condition_comparison, transcript_expression_and_modification_analysis,
           gene_basic_statistics, metagene_plot, transcript_basic_statistics]