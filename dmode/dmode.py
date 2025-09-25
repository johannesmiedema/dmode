import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import ttest_ind, fisher_exact, hypergeom
from dmode.utility import Generate_volcano_plots, Convert_bed_to_df, gtf_to_df
import numpy as np
from math import log, exp, isinf
import statsmodels.api as sm
from scipy.stats import f, chi2, rankdata
from tqdm import tqdm

"""
Variables that can be extracted after DmodE analysis:


    - chr_names = list of all the chomosome names

    - chr_dfs = it is a dictionary where keys or flag are the chromosome.
                inside each flag, you can find a pandas dataframe (df) that
                contains all the siginificant detected RNA modification 
                positions for each sample.

    - chr_DmodE_dt = dictionary containing the differential modification
                     expression of the data. for each delta time (dt) it
                     is possible to find another dictionary that has keys
                     for each chromosome. inside each chromosome flag,
                     you can find a pandas dataframe that calculate the
                     modification differential expression for the selected
                     chromosome.

    - chr_DmodE_dt_filtered = same ad chr_DmodE_dt, but position were filtered
                              for p value < 0.05.

    - relevant_genes_dt = extract for each dt, the genes that are affected by
                            relevant positions (p < 0.05) obtained from the
                            differential modification expression. it is a list.                            

DmodE was created to analyze several data over time and calculate the differential
expression profile for each dt. However, it can be also used for normal "control" vs 
"condition" situation.                            

"""


class DmodE:
    """
    Differential Modification Expression (DmodE) analysis tool for genomic modification data.
    
    This class provides functionality for analyzing differential DNA/RNA modifications 
    (such as methylation) between different experimental conditions. It supports 
    preprocessing of modification data, statistical testing, and identification of 
    significantly modified genomic positions and genes.
    
    Attributes
    ----------
    data_files : list
        List of file paths containing modification data.
    conditions : list
        List of condition labels corresponding to each data file.
    reference_levels : list
        List of reference condition levels for comparisons.
    comparisons : list of tuples
        All pairwise comparisons between reference and condition levels.
    chr_names : list
        List of chromosome names (chr1-chr22, chrX, chrY).
    dataframe_condition_dict : dict
        Dictionary mapping conditions to their processed dataframes.
    comparisons_dict : dict
        Dictionary containing results of differential modification analysis.
        
    Examples
    --------
    >>> # Initialize with metadata file
    >>> dme = DmodE(metadata="samples.tsv", reference_levels=["control"])
    
    >>> # Or initialize manually
    >>> dme = DmodE(
    ...     data_files=["sample1.bed", "sample2.bed"],
    ...     conditions=["control", "treatment"], 
    ...     reference_levels=["control"]
    ... )
    
    >>> # Preprocess data and run analysis
    >>> dme.Preprocess_Data(coverage_filter=5, mod_freq_filter=0.1)
    >>> results = dme.Diff_mod_expression(correction_method="SLIM")
    """
    def __init__(
        self,
        metadata: str = None,
        data_files: str = None,
        conditions: list = None,
        reference_levels: list = None,
    ):
        """
        Initialize DmodE object with sample information and experimental design.
        
        Parameters
        ----------
        metadata : str, optional
            Path to tab-separated metadata file containing 'File' and 'Condition' columns.
            If provided, data_files and conditions are read from this file.
        data_files : list of str, optional
            List of file paths to modification data files. Required if metadata is None.
        conditions : list of str, optional
            List of condition labels for each data file. Required if metadata is None.
        reference_levels : list of str
            List of condition labels to use as reference levels in comparisons.
            
        Notes
        -----
        Either metadata OR both data_files and conditions must be provided.
        The metadata file should be tab-separated with headers 'File' and 'Condition'.
        """
        if metadata == None:
            self.data_files = data_files
            self.conditions = conditions

        else:
            self.data_files = list(pd.read_csv(metadata, sep="\t", header=0)["File"])
            self.conditions = list(
                pd.read_csv(metadata, sep="\t", header=0)["Condition"]
            )
            self.conditions = [str(i) for i in self.conditions]
            
        for data_file,condition in zip(self.data_files,self.conditions):
            print(f"\n###\nFile: {data_file}\nCondition: {condition}\n###\n")


        self.reference_levels = reference_levels
        self.comparisons = []
        for ref_level in self.reference_levels:
            for cond_level in list(set(self.conditions)):
                if not ref_level == cond_level:
                    self.comparisons.append((ref_level, cond_level))
                else:
                    continue



    def Preprocess_Data(self, coverage_filter, mod_freq_filter) -> dict:
        """
        Load and preprocess modification data files with filtering criteria.
        
        This method reads all modification data files, applies coverage and modification
        frequency filters, and organizes the data by experimental condition. Each
        genomic position is assigned a unique position token for cross-sample matching.
        
        Parameters
        ----------
        coverage_filter : int
            Minimum read coverage required for a position to be included in analysis.
        mod_freq_filter : float
            Minimum modification frequency (0-1) required for inclusion.
            
        Returns
        -------
        dict
            Dictionary mapping condition names to a dictionary of mapping filtered DataFrames to the samplename.
            Each DataFrame contains modification data for one sample. 
            Structure: {Condition: {sample_name: dataframe}}
            
        Notes
        -----
        Input files are expected to be tab-separated with the following columns:
        - chrom, start position, end position, modified base code, score, strand,
        - start position 2, end position 2, color, Nvalid_cov, fraction modified,
        - Nmod, Ncanonical, Nother_mod, Ndelete, Nfail, Ndiff, Nnocall
        
        The method adds a 'position_token' column combining genomic coordinates,
        strand, and modification type for unique position identification.
        """
        # Folder with your files
        # data_list = os.listdir(self.data_folder)

        # Read all files
        all_dataframes = {
            fp:pd.read_csv(fp, delimiter="\t", header=None) for fp in self.data_files
        }
  
        for df in all_dataframes.values():
            df.columns = [
                "chrom",
                "start position",
                "end position",
                "modified base code",
                "score",
                "strand",
                "start position 2",
                "end position 2",
                "color",
                "Nvalid_cov",
                "fraction modified",
                "Nmod",
                "Ncanonical",
                "Nother_mod",
                "Ndelete",
                "Nfail",
                "Ndiff",
                "Nnocall",
            ]
        dataframe_condition_dict = {}
        for idx, (df_Data, condition) in enumerate(
            zip(all_dataframes, self.conditions)
        ):
            dataframe_condition_dict[condition] = {}
        for idx, (df_Data, condition) in enumerate(
            zip(all_dataframes, self.conditions)
        ):  
            #reformat sample name for labeling
            df_name = df_Data
            absolute_path = str.split(df_name, "/")[-1]
            sample_name = str.split(absolute_path,".")[0]
            #Filter dataframe by coverage and modification frequency
            df_Data = all_dataframes[df_Data]
            df_Data_filtered = df_Data[
                (df_Data["Nvalid_cov"] >= coverage_filter)
                & (df_Data["fraction modified"] >= mod_freq_filter)
            ]
            df_Data_filtered = df_Data_filtered.copy()
            df_Data_filtered["position_token"] = [
                f"{chrom}:{start}:{end}:{strand}:{mod_type}"
                for chrom, start, end, strand, mod_type in zip(
                    df_Data_filtered["chrom"],
                    df_Data_filtered["start position"],
                    df_Data_filtered["end position"],
                    df_Data_filtered["strand"],
                    df_Data_filtered["modified base code"],
                )
            ]
            dataframe_condition_dict[condition][sample_name]=df_Data_filtered
        self.dataframe_condition_dict = dataframe_condition_dict

        # Chromosome processing
        possible_chromosomes = []
        for chr_df in list(all_dataframes.values()):
            possible_chromosomes = possible_chromosomes + list(chr_df["chrom"])
        self.chr_names = list(reversed(sorted(list(set(possible_chromosomes)))))

        return dataframe_condition_dict


