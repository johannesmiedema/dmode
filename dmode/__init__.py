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
from dmode.utility import Generate_volcano_plots, Generate_volcano_plot_single_chr, Convert_bed_to_df, gtf_to_df
from dmode.dmode import DmodE
import argparse
import gtfparse as gtf_parse