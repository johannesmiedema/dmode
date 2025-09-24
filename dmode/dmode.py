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

    def logReg(
        self,
        counts_modified_sites,
        counts_unmodified_sites,
        treatment,
        vars_df,
        overdispersion="MN",
        effect="predicted",
        test="F",
        id=None,
        ref_level=None,
        cond_level=None
    ):
        """
        Fit a logistic regression model for modification data using GLM with a binomial family.

        Parameters
        ----------
        counts_modified_sites : list or array-like of int
            Counts of modified sites (e.g., methylated reads) for each sample.
        counts_unmodified_sites : list or array-like of int
            Counts of unmodified sites (e.g., unmethylated reads) for each sample.
        treatment : list or array-like
            Treatment group labels corresponding to each sample.
            Used as the main explanatory variable.
        vars_df : pandas.DataFrame or None
            Optional additional covariates to include in the regression model.
            If None or empty, only treatment is used.
        overdispersion : {"none", "MN"}
            Method for handling overdispersion:
                - "none" : assume no overdispersion (phi = 1).
                - "MN"   : estimate overdispersion using Pearson residuals
                        and ensure phi ≥ 1.
                # (future: "shrinkMN" could be supported)
        effect : {"wmean", "mean", "predicted"}
            Method for computing effect size between groups:
                - "wmean" : weighted mean methylation per group.
                - "mean" : simple average methylation proportion per group.
                - "predicted" : mean fitted value (from model prediction) per group.
        test : {"F", "Chisq"}
            Type of statistical test for deviance:
                - "F" : F-test (only if overdispersion phi > 1).
                - "Chisq" : Chi-squared test.
        id : str
            Identifier of the modification site of interest.

        Returns
        -------
        result : dict
            Dictionary with keys:
                - "mod_freq_diff" : float
                    Difference in methylation percentage (group 2 – group 1).
                - "p.value" : float
                    P-value from the chosen test (F or Chi-squared).
                - "q.value" : float
                    Same as p-value (placeholder for multiple testing correction).
                - "id" : str
                    Identifier passed to the function.
                - "meth_<group>" : float
                    Group-specific methylation percentage estimates, where `<group>`
                    corresponds to treatment labels.

        Notes
        -----
        - The model is fit using `statsmodels.GLM` with a binomial family,
        weights equal to total read counts per sample.
        - Overdispersion is handled by adjusting the test statistic with `phi`.
        - For >2 treatment groups, `mod_freq_diff` is defined as the difference
        between the maximum and minimum methylation across groups.
        - Intended for analyzing site-level methylation (or other binary event counts)
        between conditions.
        """
        counts = np.array(counts_modified_sites + counts_unmodified_sites)
        treatment = np.array(treatment)
        # correct counts and treatment for NAs in counts

        number_of_all_reads = counts[: len(counts) // 2] + counts[len(counts) // 2 :]
        number_of_modified_reads = counts[: len(counts) // 2]
        proportion_mod_by_all = number_of_modified_reads / number_of_all_reads
        counts = list(counts)
        treatment = list(treatment)
        # full model formula
        if vars_df is None or vars_df.empty:
            vars_combined = pd.DataFrame({"treatment": treatment})
        else:
            vars_combined = pd.concat(
                [
                    pd.Series(treatment, name="treatment"),
                    vars_df.reset_index(drop=True),
                ],
                axis=1
            )
        vars_combined_dummies = pd.get_dummies(vars_combined, drop_first=True)
        modelMat = sm.add_constant(vars_combined_dummies)
        modelMat = modelMat.astype(float)
        glm_full = sm.GLM(proportion_mod_by_all, modelMat, family=sm.families.Binomial(), var_weights=number_of_all_reads)
        logReg_obj = glm_full.fit()
        fitted_values = logReg_obj.fittedvalues
        number_of_parameters = len(logReg_obj.params)

        if vars_combined.shape[1] > 1:
            covariat_matrix = sm.add_constant(
                pd.get_dummies(vars_combined.iloc[:, 1:], drop_first=True)
            )
            covariat_matrix = covariat_matrix.astype(float)
            objCov = sm.GLM(proportion_mod_by_all, covariat_matrix, family=sm.families.Binomial(), var_weights=number_of_all_reads)
            objCov = objCov.fit()
            deviance = objCov.deviance - logReg_obj.deviance
            ddf = objCov.df_resid - logReg_obj.df_resid
        else:
            deviance = logReg_obj.null_deviance - logReg_obj.deviance
            ddf = (logReg_obj.nobs - 1) - logReg_obj.df_resid

        # compute overdispersion
        if overdispersion == "none":
            phi = 1
        else:
            uresids = (number_of_modified_reads - number_of_all_reads * fitted_values) / np.sqrt(fitted_values * (number_of_all_reads - number_of_all_reads * fitted_values))
            phi_raw = np.sum(uresids**2) / (len(number_of_all_reads) - number_of_parameters)
            if overdispersion == "MN":
                phi = max(phi_raw, 1)
        # elif overdispersion == "shrinkMN":
        #     df_prior = parShrinkMN.get("df.prior", 0)
        #     var_prior = parShrinkMN.get("var.prior", 1)
        #     df_total = (len(number_of_all_reads)-number_of_parameters) + df_prior
        #     phi = max(((len(number_of_all_reads)-number_of_parameters) * phi_raw + df_prior*var_prior)/df_total, 1)

        if test == "F" and phi > 1:
            test_type = "F"
        else:
            test_type = "Chisq"

        # p-value calculation
        if test_type == "F":
            p_value = f.sf(deviance / phi, ddf, len(number_of_all_reads) - number_of_parameters)
        else:
            p_value = chi2.sf(deviance / phi, 1)

        if np.isnan(p_value):
            p_value = 1

        # effect size calculation
        if effect == "wmean":
            modifications = (
                pd.DataFrame({"number_of_modified_reads": number_of_modified_reads, "number_of_all_reads": number_of_all_reads, "treatment": treatment})
                .groupby("treatment")
                .sum()
            )
            modifications = modifications["number_of_modified_reads"] / modifications["number_of_all_reads"]
        elif effect == "mean":
            modifications = pd.Series(proportion_mod_by_all).groupby(treatment).mean()
        elif effect == "predicted":
            modifications = pd.Series(fitted_values).groupby(treatment).mean()

        # difference
        if len(np.unique(treatment)) > 2:
            mod_freq_diff = modifications.max() - modifications.min()
        else:
            mod_freq_diff = float(modifications[ref_level]) - float(modifications[cond_level])

        result = {"mod_freq_diff": 100 * mod_freq_diff, "pvalue": p_value, "id": id}
        for name, val in modifications.items():
            result[f"mod_freq_{name}"] = 100 * val
        return result

    def fisher_exact_test(
        self, table: np.array, id: str, ref_level: str, cond_level: str
    ):
        """
        Perform Fisher's exact test on a 2x2 contingency table and compute methylation difference.

        Parameters
        ----------
        table : np.ndarray of shape (2, 2)
            A 2x2 contingency table with:
                - Rows representing conditions (e.g., Condition A, Condition B)
                - Columns representing counts (e.g., modified vs. unmodified)
        id : str
            Identifier for the modification site of interest.

        Returns
        -------
        dict
            Dictionary containing:
                - "mod_freq_diff" : float
                    Difference in modification percentage between Condition B and Condition A
                    (in percentage points).
                - "oddsratio" : float
                    Odds ratio from Fisher's exact test.
                - "p-value" : float
                    P-value from Fisher's exact test.
                - "id" : str
                    Passed identifier of the modification site.

        Notes
        -----
        - The function assumes `table` is exactly 2x2.
        - `mod_freq_diff` is computed as:

        (modified_sample / total_sample - modified_ctrl / total_ctrl) * 100
        """
        # Table must have format
        # Perform Fisher's exact test
        oddsratio, p_value = fisher_exact(table)
        mod_freq_diff = (
            (table[1, 0] / table[1, :].sum()) - (table[0, 0] / table[0, :].sum())
        ) * 100
        return {
            "mod_freq_diff": mod_freq_diff,
            # "oddsratio":oddsratio,
            "pvalue": p_value,
            "id": id,
            f"mod_freq_{ref_level}": (table[1, 0] / table[1, :].sum()) * 100,
            f"mod_freq_{cond_level}": (table[0, 0] / table[0, :].sum()) * 100,
        }

    def SLIMfunc(self, raw_pvalues, STA=0.1, Divi=10, Pz=0.05, B=100, Bplot=False):
        """
        Perform SLIM (Significance Level-based Iterative Method) multiple testing correction.
        
        This method implements a more sophisticated alternative to Benjamini-Hochberg
        correction by estimating the proportion of true null hypotheses (π₀) and
        adjusting the false discovery rate accordingly.
        
        Parameters
        ----------
        raw_pvalues : array-like
            List/array of raw p-values to be corrected.
        STA : float, default 0.1
            Starting threshold for π₀ estimation.
        Divi : int, default 10
            Number of divisions for linear fitting in π₀ estimation.
        Pz : float, default 0.05
            Target false discovery rate threshold.
        B : int, default 100
            Number of quantiles to explore for optimization.
        Bplot : bool, default False
            Whether to generate diagnostic plots.
            
        Returns
        -------
        np.ndarray
            Array of adjusted p-values (q-values) in the same order as input.
            
        Notes
        -----
        The SLIM method:
        1. Estimates π₀ (proportion of true nulls) using linear regression
        2. Searches over quantiles to find optimal π₀ estimate
        3. Computes q-values using the estimated π₀
        4. Controls FDR at the specified level (Pz)
        
        This method can be more powerful than standard Benjamini-Hochberg when
        the proportion of true alternatives is high.
        """
        raw_pvalues = np.array(raw_pvalues)
        number_of_pvalues = len(raw_pvalues)

        # -------------------------
        # 1. Observed points
        lambda_ga = np.arange(0, 1.001, 0.001)

        def f1(lambda_, raw_pvalues):
            return np.sum(raw_pvalues < lambda_) / len(raw_pvalues)

        gamma_ga = np.array([f1(lambda_i, raw_pvalues) for lambda_i in lambda_ga])
        #Gamma = gamma_ga.copy()
        #alpha_mtx = gamma_ga[np.where(lambda_ga == 0.05)]

        # -------------------------
        # 2. Estimation of pi0 by linear model
        pi0_mtx = []
        itv = (1 - STA) / Divi
        for i in range(1, Divi + 1):
            cutoff = STA + (i / Divi) * (1 - STA)
            lambda_seq = np.linspace(cutoff - itv, cutoff, int(10) + 1)
            gamma_seq = np.array([f1(l, raw_pvalues) for l in lambda_seq])
            # simple linear regression
            slope, intercept = np.polyfit(lambda_seq, gamma_seq, 1)
            pi0_mtx.append(slope)

        # -------------------------
        # 3. Searching over quantiles
        if B <= 1:
            B = 100
        quapoint_mtx = np.linspace(0.01, 0.99, B)

        pi0s_est_COM = []
        P_pi1_mtx = []
        pi1_act_mtx = []
        n_com = []
        Num_mtx = []
        maxFDR_mtx = []

        for qua_point in quapoint_mtx:
            pi0_combLR = min(np.quantile(pi0_mtx, qua_point), 1)
            pi0_est = pi0_combLR

            pi0s_est_COM.append(pi0_est)

            # condition for P_pi1
            idx = max(int(len(raw_pvalues) * (1 - pi0_est)), 1) - 1
            P_pi1 = np.sort(raw_pvalues)[idx]
            P_pi1_mtx.append(P_pi1)

            maxFDR = Pz * pi0_est / (1 - (1 - Pz) * pi0_est)
            maxFDR_mtx.append(maxFDR)

            # compute q-values
            # simple BH-like q-value approximation
            def QValuesfun(pvals, pi0):
                number_of_pvalues_ = len(pvals)
                sorted_idx = np.argsort(pvals)
                sorted_pvals = pvals[sorted_idx]
                qvals = pi0 * sorted_pvals * number_of_pvalues_ / np.arange(1, number_of_pvalues_ + 1)
                qvals = np.minimum.accumulate(qvals[::-1])[::-1]
                qvals_out = np.empty_like(qvals)
                qvals_out[sorted_idx] = qvals
                return qvals_out

            qvalues_combLR = QValuesfun(raw_pvalues, pi0_est)
            selected = np.where(qvalues_combLR < maxFDR)[0]
            n_com.append(selected)
            Num_mtx.append(len(selected))
            pi1_act_mtx.append(len(selected) / len(raw_pvalues))

        # -------------------------
        # 4. Judging by max FDR
        pi1s_est_COM = 1 - np.array(pi0s_est_COM)
        Diff = np.sum(raw_pvalues <= Pz) / len(raw_pvalues) - np.array(pi1_act_mtx)

        loc = np.argmin(np.abs(Diff))
        Diff_loc = Diff[loc]
        selQuantile = quapoint_mtx[loc]
        pi0_Est = min(1, pi0s_est_COM[loc])
        maxFDR_Pz = Pz * pi0_Est / (1 - (1 - Pz) * pi0_Est)

        # -------------------------
        # 5. Optional plotting
        if Bplot:
            plt.figure(figsize=(12, 5))

            plt.subplot(1, 2, 1)
            plt.hist(raw_pvalues, bins=50)
            plt.title("Histogram of p-values")

            plt.subplot(1, 2, 2)
            plt.plot(lambda_ga, gamma_ga, label="CPD of p-value")
            qValues = QValuesfun(raw_pvalues, pi0_Est)
            gammaq_ga = np.array([f1(l, qValues) for l in lambda_ga])
            plt.plot(lambda_ga, gammaq_ga, "--", color="blue", label="CPD of q-value")
            plt.axvline(Pz, color="black", linestyle=":", label=f"Pmax={Pz}")
            plt.axvline(
                maxFDR_Pz, color="blue", linestyle=":", label=f"FDRmax={maxFDR_Pz:.2f}"
            )
            plt.title("Relationship of p- and q-value")
            plt.legend()

            plt.show()

        m = len(raw_pvalues)
        sorted_idx = np.argsort(raw_pvalues)
        sorted_pvals = raw_pvalues[sorted_idx]

        qvals = pi0_Est * sorted_pvals * m / np.arange(1, m + 1)
        qvals = np.minimum.accumulate(qvals[::-1])[::-1]  # ensure monotonicity

        padj = np.empty_like(qvals)
        padj[sorted_idx] = qvals
        return padj

    def benjamini_hochberg(self, pvals):
        """
        Perform Benjamini-Hochberg multiple testing correction.
        
        This method implements the standard Benjamini-Hochberg procedure for
        controlling the false discovery rate (FDR) in multiple hypothesis testing.

        Parameters
        ----------
        pvals : array-like
            List or array of raw p-values to be corrected.

        Returns
        -------
        np.ndarray
            Array of adjusted p-values (FDR-corrected) in the same order as input.
            
        Notes
        -----
        The Benjamini-Hochberg procedure:
        1. Sort p-values in ascending order
        2. For the i-th smallest p-value, compute: p_i * m / i
        3. Enforce monotonicity by taking cumulative minimum from largest to smallest
        4. Return adjusted p-values in original order
        
        This is the most commonly used FDR correction method and is appropriate
        when you want to control the expected proportion of false discoveries.
        """
        pvals = np.array(pvals)
        n = len(pvals)
        sorted_idx = np.argsort(pvals)
        sorted_pvals = pvals[sorted_idx]

        # BH adjustment
        adjusted = sorted_pvals * n / (np.arange(1, n + 1))
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]  # ensure monotonicity

        # Return in original order
        bh_pvals = np.empty_like(adjusted)
        bh_pvals[sorted_idx] = adjusted
        return bh_pvals

    def Diff_mod_expression(self, correction_method="SLIM", output_folder=""):
        """
        Perform differential modification analysis between all specified comparisons.
        
        This is the main analysis method that compares modification levels between
        reference and condition groups for all overlapping genomic positions.
        Statistical testing is performed using either Fisher's exact test (for 
        single replicates) or logistic regression (for multiple replicates).
        
        Parameters
        ----------
        correction_method : {"SLIM", "bh"}, default "SLIM"
            Method for multiple testing correction:
            - "SLIM" : Use SLIM method for FDR control
            - "bh" : Use Benjamini-Hochberg correction
        output_folder : str, default ""
            Directory path to save results. If empty, no files are written.
            
        Returns
        -------
        dict
            Dictionary mapping comparison names (format: "ref_VS_cond") to 
            pandas DataFrames containing:
            - Genomic coordinates (chrom, start, end, strand, mod_type)
            - Statistical test results (pvalue, padj, mod_freq_diff)
            - Condition-specific modification frequencies
            - Negative log10 adjusted p-values for visualization
            
        Notes
        -----
        - Only positions present in ALL samples of both conditions are analyzed
        - For single replicates per condition: Fisher's exact test is used
        - For multiple replicates: Logistic regression with binomial GLM is used
        - Results are saved as tab-separated files if output_folder is specified
        - Progress is shown with tqdm progress bars
        
        The method updates self.comparisons_dict with results.
        """
        comparisons_dict = {}
        base_modification_type_dict={
            "a":"m6A",
            "69426": "Am",
            "17596": "Ino",
            "17802": "psU",
            "19227": "Um",
            "19229": "Gm",
            "19228": "Cm",
            "m": "m5C"
        }
        for idx, (ref_level, cond_level) in enumerate(self.comparisons):
            print(f"### Comparison {idx + 1} of {len(self.comparisons)} ###")
            print(f"### {ref_level} vs {cond_level} ###")
            output_df = pd.DataFrame()
            reference_dfs = [df for df in list(self.dataframe_condition_dict[ref_level].values())]
            condition_dfs = [df for df in list(self.dataframe_condition_dict[cond_level].values())]
            # combined_df = pd.merge(reference_df,condition_df,how="inner",suffixes=('_ref', '_cond'))
            intersection_lists = []
            for df_element in reference_dfs + condition_dfs:
                intersection_lists.append(df_element["position_token"])
            intersecting_position_tokens = set(intersection_lists[0]).intersection(
                *intersection_lists[1:]
            )

            def filter_and_sort(df, intersecting_positions):
                df = df[df["position_token"].isin(intersecting_positions)]
                df = df.sort_values(by="position_token", ascending=True)
                return df

            reference_dfs = [
                filter_and_sort(df, intersecting_position_tokens)
                for df in list(self.dataframe_condition_dict[ref_level].values())
            ]
            condition_dfs = [
                filter_and_sort(df, intersecting_position_tokens)
                for df in list(self.dataframe_condition_dict[cond_level].values())
            ]
            intersecting_position_tokens = sorted(intersecting_position_tokens)

            results_list = []
            for idx, position_token in tqdm(
                enumerate(intersecting_position_tokens),
                total=len(intersecting_position_tokens),
            ):
                if len(reference_dfs) == 1 and len(condition_dfs) == 1:
                    ref_temp_df = reference_dfs[0].iloc[idx, :].to_dict()
                    cond_temp_df = condition_dfs[0].iloc[idx, :].to_dict()
                    ref_modified_counts = ref_temp_df["Nmod"]
                    ref_unmodifed_counts = (
                        ref_temp_df["Nvalid_cov"] - ref_temp_df["Nmod"]
                    )
                    cond_modified_counts = cond_temp_df["Nmod"]
                    cond_unmodified_counts = (
                        cond_temp_df["Nvalid_cov"] - cond_temp_df["Nmod"]
                    )
                    fisher_exact_test_table = np.array(
                        [
                            [ref_modified_counts, ref_unmodifed_counts],
                            [cond_modified_counts, cond_unmodified_counts],
                        ]
                    )
                    test_results = self.fisher_exact_test(
                        table=fisher_exact_test_table,
                        id=position_token,
                        ref_level=ref_level,
                        cond_level=cond_level,
                    )
                    test_results["positions"] = position_token
                else:
                    counts_modified = []
                    counts_unmodified = []
                    treatment = []
                    for reference_df in reference_dfs:
                        ref_temp_df = reference_df.iloc[idx, :].to_dict()
                        counts_modified.append(ref_temp_df["Nmod"])
                        counts_unmodified.append(
                            ref_temp_df["Nvalid_cov"] - ref_temp_df["Nmod"]
                        )
                        treatment.append(ref_level)

                    for condition_df in condition_dfs:
                        cond_temp_df = condition_df.iloc[idx, :].to_dict()
                        counts_modified.append(cond_temp_df["Nmod"])
                        counts_unmodified.append(
                            (cond_temp_df["Nvalid_cov"] - cond_temp_df["Nmod"])
                        )
                        treatment.append(cond_level)

                    test_results = self.logReg(
                        counts_modified,
                        counts_unmodified,
                        treatment,
                        vars_df=pd.DataFrame(),
                        id=position_token,
                        ref_level=ref_level,
                        cond_level=cond_level
                    )
                    test_results["positions"] = position_token

                token_split = position_token.split(":")
                test_results["chrom"] = token_split[0]
                test_results["start"] = token_split[1]
                test_results["end"] = token_split[2]
                test_results["strand"] = token_split[3]
                try:
                    test_results["mod_type"] = base_modification_type_dict[str(token_split[4])]
                    test_results["positions"] = f"{token_split[0]}:{token_split[1]}:{token_split[2]}:{token_split[3]}:{base_modification_type_dict[str(token_split[4])]}"
                except KeyError:
                    test_results["mod_type"] = str(token_split[4])
                    test_results["positions"] = f"{token_split[0]}:{token_split[1]}:{token_split[2]}:{token_split[3]}:{token_split[4]}"
                results_list.append(test_results)
            output_df = pd.concat([output_df, pd.DataFrame(results_list)], axis=0)
            if correction_method == "SLIM":
                output_df["padj"] = self.SLIMfunc(output_df["pvalue"])
            if correction_method == "bh":
                output_df["padj"] = self.benjamini_hochberg(output_df["pvalue"])
            output_df["neg_log_p"] = -np.log10(output_df["padj"])
            comparisons_dict[f"{ref_level}_VS_{cond_level}"] = pd.DataFrame(output_df)
        self.comparisons_dict = comparisons_dict
        if output_folder != "":
            os.makedirs(output_folder, exist_ok=True)
            for comparison in comparisons_dict.keys():
                os.makedirs(f"{output_folder}/{comparison}", exist_ok=True)
                self.comparisons_dict[comparison].to_csv(f"{output_folder}/{comparison}/{comparison}_diff_mod.tsv",sep="\t",index=False)
        return self.comparisons_dict
    

    def Extract_significant_positions(
        self, ref_level:str, cond_level:str, alpha:float = 0.05, chr:str="", output_folder:str=""
    ):
        """
        Extract genomic positions with significant differential modification.
        
        This method filters the results from differential modification analysis
        to identify positions that meet the statistical significance threshold.
        
        Parameters
        ----------
        ref_level : str
            Name of the reference condition level.
        cond_level : str
            Name of the comparison condition level.
        alpha : float, default 0.05
            Significance threshold for adjusted p-values.
        chr : str, default ""
            Specific chromosome to filter for. If empty, all chromosomes included.
        output_folder : str, default ""
            Directory path to save results. If empty, no files are written.
            
        Returns
        -------
        pandas.DataFrame
            DataFrame containing significant positions with columns:
            - chrom : chromosome name
            - start : start position
            - end : end position  
            - strand : strand information
            - mod_type : modification type
            
        Notes
        -----
        - Positions are filtered based on padj < alpha
        - Results can be optionally filtered by chromosome
        - Output is saved as tab-separated file if output_folder is specified
        - This creates a BED-like format suitable for genomic analysis tools
        """
        if chr == "":
            filtered_df = self.comparisons_dict[f"{ref_level}_VS_{cond_level}"]
            filtered_df = filtered_df[(filtered_df["padj"] < alpha)]
            # Create BED DataFrame
            bed_df = pd.DataFrame(
                filtered_df, columns=["chrom", "start", "end", "strand", "mod_type"]
            )
            if output_folder != "":
                comparison = f"{ref_level}_VS_{cond_level}"
                os.makedirs(output_folder, exist_ok=True)
                os.makedirs(f"{output_folder}/{comparison}", exist_ok=True)
                bed_df.to_csv(f"{output_folder}/{comparison}/{ref_level}_VS_{cond_level}_significant_diff_mod.tsv",sep="\t",index=False)
            return bed_df
        else:
            filtered_df = self.comparisons_dict[f"{ref_level}_VS_{cond_level}"]
            filtered_df = filtered_df[
                (filtered_df["padj"] < alpha) & (filtered_df["chrom"] == chr)
            ]
            # Create BED DataFrame
            bed_df = pd.DataFrame(
                filtered_df, columns=["chrom", "start", "end", "strand", "mod_type"]
            )
            if output_folder != "":
                comparison = f"{ref_level}_VS_{cond_level}"
                os.makedirs(output_folder, exist_ok=True)
                os.makedirs(f"{output_folder}/{comparison}", exist_ok=True)
                bed_df.to_csv(f"{output_folder}/{comparison}/{ref_level}_VS_{cond_level}_significant_diff_mod.tsv",sep="\t",index=False)
            return bed_df

    def Extract_significant_genes(
        self, gtf_df:pd.DataFrame, ref_level, cond_level, alpha: float = 0.05, genes_only:bool=True, output_folder:str=""
    ):
        """
        Identify genes containing significantly differentially modified positions.
        
        This method intersects significantly modified genomic positions with gene
        annotations from a GTF file to identify genes that may be affected by
        differential modification.
        
        Parameters
        ----------
        gtf_file : str
            Path to GTF annotation file containing gene coordinates.
        ref_level : str
            Name of the reference condition level.
        cond_level : str
            Name of the comparison condition level.
        alpha : float, default 0.05
            Significance threshold for adjusted p-values.
        genes_only : bool, default True
            Whether to return only gene-level information (currently not implemented).
        output_folder : str, default ""
            Directory path to save results. If empty, no files are written.
            
        Returns
        -------
        pandas.DataFrame
            DataFrame containing genes with significant modifications:
            - gene_name : gene symbol/name
            - gene_id : gene identifier
            - chrom : chromosome name
            - start : modification start position
            - end : modification end position
            - strand : strand information
            - mod_type : modification type
            
        Notes
        -----
        - Uses genomic overlap to match modification positions to genes
        - Requires strand-specific matching between modifications and genes
        - Multiple modifications per gene will result in multiple rows
        - Progress is shown with tqdm progress bar
        - Results saved as tab-separated file if output_folder is specified
        
        The GTF file should contain gene annotations with gene_id and gene_name
        attributes in the standard GTF format.
        """
        filtered_df = self.comparisons_dict[f"{ref_level}_VS_{cond_level}"]
        filtered_df = filtered_df[
            ["chrom", "start", "end", "strand", "mod_type"]
        ]

        
        significant_genes_list = []
        #Find all intersecting genes between differentially modified sites and genes in gtf file
        for index,row in tqdm(filtered_df.iterrows(), total=filtered_df.shape[0]):
            temp_gtf_df = gtf_df[(gtf_df['seqname'] == row["chrom"]) & (gtf_df['start'] <= int(row["start"])) & (gtf_df['end'] >= int(row["end"])) & (gtf_df['strand'] == row["strand"])]
            if isinstance(temp_gtf_df, pd.Series):
                list_element = {"chrom":row["chrom"],"start":row["start"],"end":row["end"],"strand":row["strand"],"mod_type":row["mod_type"],"gene_id":gtf_df["gene_id"],"gene_name":gtf_df["gene_name"]}
                significant_genes_list.append(list_element)
            else:
                for index2,row2 in temp_gtf_df.iterrows():
                    list_element = {"chrom":row["chrom"],"start":row["start"],"end":row["end"],"strand":row["strand"],"mod_type":row["mod_type"],"gene_id":row2["gene_id"],"gene_name":row2["gene_name"]}
                    significant_genes_list.append(list_element)
        
        #Create dataframe of extracted combinations
        significant_genes_df = pd.DataFrame(significant_genes_list)
        significant_genes_df = significant_genes_df[["gene_name","gene_id","chrom","start","end","strand","mod_type"]]
        #Write dataframe
        if output_folder != "":
            comparison = f"{ref_level}_VS_{cond_level}"
            os.makedirs(output_folder, exist_ok=True)
            os.makedirs(f"{output_folder}/{comparison}", exist_ok=True)
            significant_genes_df.to_csv(f"{output_folder}/{comparison}/{ref_level}_VS_{cond_level}_diff_mod_genes.tsv",sep="\t",index=False)
        return significant_genes_df
