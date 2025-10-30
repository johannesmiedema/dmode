import pandas as pd
from dmode.differential_expression_analysis import (merge_single_sample_feature_count_tables,
                                                    merge_single_sample_salmon_count_tables)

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
    >>> results = dme.diff_gene_mod_expression(correction_method="SLIM")
    """
    def __init__(
        self
    ):
        return None


    def diff_gene_mod_preprocess_data(self, 
        metadata: str = None,
        data_files: str = None,
        conditions: list = None,
        samplenames: list = None,
        reference_levels: list = None,
        coverage_filter:int = 20, 
        mod_freq_filter:float = 10) -> dict:
        """
        Load and preprocess modification data files with filtering criteria.
        
        This method reads all modification data files, applies coverage and modification
        frequency filters, and organizes the data by experimental condition. Each
        genomic position is assigned a unique position token for cross-sample matching.
        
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
        coverage_filter : int
            Minimum read coverage required for a position to be included in analysis.
        mod_freq_filter : float
            Minimum modification frequency (0-1) required for inclusion.
            
        Returns
        -------
        dict
            Dictionary mapping condition names to a dictionary of mapping filtered DataFrames to the samplename.
            Each DataFrame contains modification data for one sample. 
            Structure: {Condition: {Sample: Dataframe}}
            
        Notes
        -----
        Input files are expected to be tab-separated with the following columns:
        - chrom, start position, end position, modified base code, score, strand,
        - start position 2, end position 2, color, Nvalid_cov, fraction modified,
        - Nmod, Ncanonical, Nother_mod, Ndelete, Nfail, Ndiff, Nnocall
        
        The method adds a 'position_token' column combining genomic coordinates,
        strand, and modification type for unique position identification.
        """
        if metadata == None:
            self.diff_gene_mod_data_files = data_files
            self.diff_gene_mod_conditions = conditions
            self.diff_gene_mod_samplenames = samplenames

        else:
            self.diff_gene_mod_data_files = list(pd.read_csv(metadata, sep="\t", header=0)["File"])
            self.diff_gene_mod_conditions = list(
                pd.read_csv(metadata, sep="\t", header=0)["Condition"]
            )
            self.diff_gene_mod_conditions = [str(i) for i in self.diff_gene_mod_conditions]
            
            
            self.diff_gene_mod_samplenames = list(
                pd.read_csv(metadata, sep="\t", header=0)["Sample"]
            )
            self.diff_gene_mod_samplenames = [str(i) for i in self.diff_gene_mod_samplenames]
            
            
        for data_file, condition, sample in zip(self.diff_gene_mod_data_files,self.diff_gene_mod_conditions, self.diff_gene_mod_samplenames):
            print(f"\n###\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n###\n")


        self.diff_gene_mod_reference_levels = reference_levels
        self.diff_gene_mod_comparisons = []
        for ref_level in self.diff_gene_mod_reference_levels:
            for cond_level in list(set(self.diff_gene_mod_conditions)):
                if not ref_level == cond_level:
                    self.diff_gene_mod_comparisons.append((ref_level, cond_level))
                else:
                    continue
        # Folder with your files
        # data_list = os.listdir(self.data_folder)

        # Read all files
        all_dataframes = {
            fp:pd.read_csv(fp, delimiter="\t", header=None) for fp in self.diff_gene_mod_data_files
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
        for idx, (df_Data, condition, sample) in enumerate(
            zip(all_dataframes, self.diff_gene_mod_conditions, self.diff_gene_mod_samplenames)
        ):
            dataframe_condition_dict[condition] = {}
        for idx, (df_Data, condition, sample) in enumerate(
            zip(all_dataframes, self.diff_gene_mod_conditions, self.diff_gene_mod_samplenames)
        ):  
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
            dataframe_condition_dict[condition][sample]=df_Data_filtered
        self.diff_gene_mod_dataframe_condition_dict = dataframe_condition_dict

        # Chromosome processing
        possible_chromosomes = []
        for chr_df in list(all_dataframes.values()):
            possible_chromosomes = possible_chromosomes + list(chr_df["chrom"])
        self.diff_gene_mod_chr_names = list(reversed(sorted(list(set(possible_chromosomes)))))
        return self
    
    def diff_transcript_mod_preprocess_data(self, 
        metadata: str = None,
        data_files: str = None,
        conditions: list = None,
        samplenames: list = None,
        reference_levels: list = None,
        coverage_filter:int = 20, 
        mod_freq_filter:float = 10) -> dict:
        """
        Load and preprocess modification data files with filtering criteria.
        
        This method reads all modification data files, applies coverage and modification
        frequency filters, and organizes the data by experimental condition. Each
        genomic position is assigned a unique position token for cross-sample matching.
        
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
        if metadata == None:
            self.diff_transcript_mod_data_files = data_files
            self.diff_transcript_mod_conditions = conditions
            self.diff_transcript_mod_samplenames = samplenames

        else:
            self.diff_transcript_mod_data_files = list(pd.read_csv(metadata, sep="\t", header=0)["File"])
            self.diff_transcript_mod_conditions = list(
                pd.read_csv(metadata, sep="\t", header=0)["Condition"]
            )
            self.diff_transcript_mod_conditions = [str(i) for i in self.diff_transcript_mod_conditions]
            
            self.diff_transcript_mod_samplenames = list(
                pd.read_csv(metadata, sep="\t", header=0)["Sample"]
            )
            self.diff_transcript_mod_samplenames = [str(i) for i in self.diff_transcript_mod_samplenames]
            
        for data_file,condition,sample in zip(self.diff_transcript_mod_data_files,self.diff_transcript_mod_conditions,self.diff_transcript_mod_samplenames):
            print(f"\n###\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n###\n")


        self.diff_transcript_mod_reference_levels = reference_levels
        self.diff_transcript_mod_comparisons = []
        for ref_level in self.diff_transcript_mod_reference_levels:
            for cond_level in list(set(self.diff_transcript_mod_conditions)):
                if not ref_level == cond_level:
                    self.diff_transcript_mod_comparisons.append((ref_level, cond_level))
                else:
                    continue
        # Folder with your files
        # data_list = os.listdir(self.data_folder)

        # Read all files
        all_dataframes = {
            fp:pd.read_csv(fp, delimiter="\t", header=None) for fp in self.diff_transcript_mod_data_files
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
        for idx, (df_Data, condition, sample) in enumerate(
            zip(all_dataframes, self.diff_transcript_mod_conditions, self.diff_transcript_mod_samplenames)
        ):
            dataframe_condition_dict[condition] = {}
        for idx, (df_Data, condition, sample) in enumerate(
            zip(all_dataframes, self.diff_transcript_mod_conditions, self.diff_transcript_mod_samplenames)
        ):  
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
            dataframe_condition_dict[condition][sample]=df_Data_filtered
        self.diff_transcript_mod_dataframe_condition_dict = dataframe_condition_dict

        # Chromosome processing
        possible_chromosomes = []
        for chr_df in list(all_dataframes.values()):
            possible_chromosomes = possible_chromosomes + list(chr_df["chrom"])
        self.diff_transcript_mod_chr_names = list(reversed(sorted(list(set(possible_chromosomes)))))
        return self

    def diff_gene_exp_preprocess_data(self, 
                                metadata: str = None,
                                data_files: str = None,
                                conditions: list = None,
                                samplenames: list = None,
                                reference_levels: list = None,
                                output_folder:str="") -> dict:
        if metadata == None:
            self.diff_gene_exp_data_files = data_files
            self.diff_gene_exp_conditions = conditions
            self.diff_gene_exp_samplenames = samplenames
        else:
            self.diff_gene_exp_data_files = list(pd.read_csv(metadata, sep="\t", header=0)["File"])
            self.diff_gene_exp_conditions = list(
                pd.read_csv(metadata, sep="\t", header=0)["Condition"]
            )
            self.diff_gene_exp_conditions = [str(i) for i in self.diff_gene_exp_conditions]
            self.diff_gene_exp_samplenames = list(
                pd.read_csv(metadata, sep="\t", header=0)["Sample"]
            )
            self.diff_gene_exp_samplenames = [str(i) for i in self.diff_gene_exp_samplenames]

            print(self.diff_gene_exp_data_files)
            print(self.diff_gene_exp_conditions)
            print(self.diff_gene_exp_samplenames)
            
        for data_file,condition,sample in zip(self.diff_gene_exp_data_files,self.diff_gene_exp_conditions,self.diff_gene_exp_samplenames):
            print(f"\n###\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n###\n")
            
        self.diff_gene_exp_reference_levels = reference_levels
        self.diff_gene_exp_comparisons = []
        for ref_level in self.diff_gene_exp_reference_levels:
            for cond_level in list(set(self.diff_gene_exp_conditions)):
                if not ref_level == cond_level:
                    self.diff_gene_exp_comparisons.append((ref_level, cond_level))
                else:
                    continue
        # Read all files
        self.diff_gene_exp_count_df, self.diff_gene_exp_conditions_df = merge_single_sample_feature_count_tables(input_files = self.diff_gene_exp_data_files, 
                                                                                                                conditions = self.diff_gene_exp_conditions, 
                                                                                                                samplenames = self.diff_gene_exp_samplenames, 
                                                                                                                output_folder=output_folder) 
        return self.diff_gene_exp_count_df, self.diff_gene_exp_conditions_df
        
    def diff_transcript_exp_preprocess_data(self, 
                                metadata: str = None,
                                data_files: str = None,
                                conditions: list = None,
                                samplenames: list = None,
                                reference_levels: list = None,
                                output_folder:str="") -> dict:
        if metadata == None:
            self.diff_transcript_exp_data_files = data_files
            self.diff_transcript_exp_conditions = conditions
            self.diff_transcript_exp_samplenames = samplenames

        else:
            self.diff_transcript_exp_data_files = list(pd.read_csv(metadata, sep="\t", header=0)["File"])
            self.diff_transcript_exp_conditions = list(
                pd.read_csv(metadata, sep="\t", header=0)["Condition"]
            )
            self.diff_transcript_exp_conditions = [str(i) for i in self.diff_transcript_exp_conditions]
            self.diff_transcript_exp_samplenames = list(
                pd.read_csv(metadata, sep="\t", header=0)["Sample"]
            )
            self.diff_transcript_exp_samplenames = [str(i) for i in self.diff_transcript_exp_samplenames]
            
        for data_file,condition,sample in zip(self.diff_transcript_exp_data_files,self.diff_transcript_exp_conditions, self.diff_transcript_exp_samplenames):
            print(f"\n###\nFile: {data_file}\nCondition: {condition}\nSample: {sample}\n###\n")


        self.diff_transcript_exp_reference_levels = reference_levels
        self.diff_transcript_exp_comparisons = []
        for ref_level in self.diff_transcript_exp_reference_levels:
            for cond_level in list(set(self.diff_transcript_exp_conditions)):
                if not ref_level == cond_level:
                    self.diff_transcript_exp_comparisons.append((ref_level, cond_level))
                else:
                    continue
        # Folder with your files
        # data_list = os.listdir(self.data_folder

        # Read all files
        self.diff_transcript_exp_count_df, self.diff_transcript_exp_conditions_df = merge_single_sample_salmon_count_tables(input_files = self.diff_transcript_exp_data_files,
                                                                                                                            conditions = self.diff_transcript_exp_conditions, 
                                                                                                                            samplenames = self.diff_transcript_exp_samplenames, 
                                                                                                                            output_folder=output_folder) 
        return self.diff_transcript_exp_count_df, self.diff_transcript_exp_conditions_df
    

