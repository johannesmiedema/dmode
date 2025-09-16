import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
import os
from tqdm import tqdm

# //////// extract mean modficiation frequency value per each chromosome ////

def Extract_mean_chr_modfreq(Filtered_data):
    """
    Calculate mean modification frequency for each chromosome in the dataset.
    
    This function computes the average modification frequency across all positions
    for each chromosome, providing a chromosome-level summary of modification patterns.
    
    Parameters
    ----------
    Filtered_data : pandas.DataFrame
        DataFrame containing modification data with columns:
        - Column 0: chromosome names (e.g., 'chr1', 'chr2', ..., 'chrY')
        - Column 10: modification frequency values (fraction modified)
        
    Returns
    -------
    numpy.ndarray
        Array of mean modification frequencies, one value per chromosome.
        Order corresponds to chromosome order in the input data (chr1 through chrY).
        
    Notes
    -----
    - The function assumes standard human chromosome naming (chr1-chr22, chrX, chrY)
    - Stops processing at 'chrY' to ensure consistent chromosome set
    - Uses the 11th column (index 10) as modification frequency values
    - Computes simple arithmetic mean across all positions per chromosome
    
    Examples
    --------
    >>> mean_freqs = Extract_mean_chr_modfreq(filtered_data)
    >>> print(f"Mean modification frequency for chr1: {mean_freqs[0]:.3f}")
    """
    Unique_names = Filtered_data.iloc[:,0].unique().tolist()
    probe = Unique_names.index('chrY')
    Unique_names = Unique_names[:probe + 1]

    mean_mod_chr = np.zeros(len(Unique_names))

    for i in range(len(Unique_names)):

        name = Unique_names[i]

        data_probe = Filtered_data[Filtered_data.iloc[:,0] == name]
        mod_freq_array = data_probe.iloc[:,10].to_numpy()

        mean_mod_chr[i] = np.mean(mod_freq_array)

    return mean_mod_chr


# //////// Generate a volcano plot for mod. differetial expression and for each chromosome ////

def Generate_volcano_plots(Chr_names:list, Data_analyzed:pd.DataFrame,alpha:float):
    """
    Generate multi-panel volcano plots showing differential modification across chromosomes.
    
    This function creates a grid of volcano plots, one for each chromosome, displaying
    the relationship between modification frequency difference and statistical significance.
    Points are colored based on significance and effect size thresholds.
    
    Parameters
    ----------
    Chr_names : list of str
        List of chromosome names to plot (e.g., ['chr1', 'chr2', ..., 'chrY']).
    Data_analyzed : pandas.DataFrame
        DataFrame containing differential modification analysis results with columns:
        - 'chrom': chromosome name
        - 'mod_freq_diff': modification frequency difference (%)
        - 'padj': adjusted p-values
        - 'neg_log_p': negative log10 of adjusted p-values
        - 'positions': genomic position identifiers
    alpha : float
        Significance threshold for adjusted p-values (e.g., 0.05).
        
    Returns
    -------
    matplotlib.figure.Figure
        Figure object containing the multi-panel volcano plots.
        
    Notes
    -----
    - Creates a 4-column grid with as many rows as needed
    - Color coding:
        - Gray: not significant or effect size < 4%
        - Blue: significant decrease (< -4% and padj < alpha)
        - Red: significant increase (> +4% and padj < alpha)
    - Includes position annotations for significant points
    - Horizontal line at -log10(p) = 1.29 (p ≈ 0.05)
    - Vertical lines at ±4% modification difference
    - X-axis range: -100% to +100%
    
    The plot helps visualize both statistical significance and biological relevance
    of modification changes across the genome.
    """
    # Define the number (X) of plots to create
    # Plots will then be shown in X rows * 4
    number_of_chromosomes = len(Chr_names)
    number_of_subplots = int(number_of_chromosomes)
    while number_of_subplots % 4 != 0:
        number_of_subplots += 1

    num_rows, num_cols = math.ceil(number_of_subplots // 4) , 4
    
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(6*num_cols, 6*num_rows))
    axes = axes.flatten()  # To easily index subplots in a 1D loop

    for i in range(number_of_chromosomes):
        ax = axes[i]
        Final_analysis_df = Data_analyzed[Data_analyzed["chrom"] == Chr_names[i]]

        # Create masks
        blue_mask = (Final_analysis_df['mod_freq_diff'] <= -4) & (Final_analysis_df['padj'] < alpha)
        red_mask = (Final_analysis_df['mod_freq_diff'] >= 4) & (Final_analysis_df['padj'] < alpha)
        gray_mask = ~(blue_mask | red_mask)

        # Plot gray points
        ax.scatter(
            Final_analysis_df.loc[gray_mask, 'mod_freq_diff'],
            Final_analysis_df.loc[gray_mask, 'neg_log_p'],
            color='gray', alpha=0.5, label='Not significant'
        )

        # Plot blue points
        ax.scatter(
            Final_analysis_df.loc[blue_mask, 'mod_freq_diff'],
            Final_analysis_df.loc[blue_mask, 'neg_log_p'],
            color='blue', alpha=0.8, label=f"Significant decrease (< -{int(alpha*100)}%)"
        )

        # Annotate blue points
        for idx, row in Final_analysis_df[blue_mask].iterrows():
            ax.text(row['mod_freq_diff'], row['neg_log_p'], str(row['positions']), 
                    fontsize=6, color='blue', ha='center', va='bottom')

        # Plot red points
        ax.scatter(
            Final_analysis_df.loc[red_mask, 'mod_freq_diff'],
            Final_analysis_df.loc[red_mask, 'neg_log_p'],
            color='red', alpha=0.8, label=f"Significant increase (> {int(alpha*100)}%)"
        )

        # Annotate red points
        for idx, row in Final_analysis_df[red_mask].iterrows():
            ax.text(row['mod_freq_diff'], row['neg_log_p'], str(row['positions']), 
                    fontsize=6, color='red', ha='center', va='bottom')

        # Decorations
        ax.set_xlabel('modification frequency difference (%)', fontsize=8)
        ax.set_ylabel('-log10(p-adjusted)', fontsize=8)
        ax.set_title(Chr_names[i], fontsize=10)
        ax.axhline(y=1.29, color='black', linestyle='--', linewidth=1)
        ax.axvline(x=4, color='black', linestyle='--', linewidth=1)
        ax.axvline(x=-4, color='black', linestyle='--', linewidth=1)
        ax.grid(True)
        ax.set_xlim(-100, 100)

        # Optional: add legend only for the first subplot
        if i == 0:
            ax.legend(fontsize=6)

    plt.tight_layout()
    return fig
    


    
def Generate_volcano_plot_single_chr(chr:str, Data_analyzed:pd.DataFrame,alpha:float):
    """
    Generate a single volcano plot for one chromosome or all chromosomes combined.
    
    This function creates a volcano plot showing the relationship between modification
    frequency difference and statistical significance, with optional chromosome filtering.
    
    Parameters
    ----------
    chr : str
        Chromosome name to plot (e.g., 'chr1'). If empty string, plots all chromosomes.
    Data_analyzed : pandas.DataFrame
        DataFrame containing differential modification analysis results with columns:
        - 'chrom': chromosome name
        - 'mod_freq_diff': modification frequency difference (%)
        - 'padj': adjusted p-values
        - 'neg_log_p': negative log10 of adjusted p-values
        - 'positions': genomic position identifiers
    alpha : float
        Significance threshold for adjusted p-values (e.g., 0.05).
        
    Returns
    -------
    matplotlib.figure.Figure
        Figure object containing the volcano plot.
        
    Notes
    -----
    - Creates a single 8x10 inch figure
    - Color coding:
        - Gray: not significant or effect size < 4%
        - Blue: significant decrease (< -4% and padj < alpha)
        - Red: significant increase (> +4% and padj < alpha)
    - Includes position annotations for significant points (fontsize=6)
    - Reference lines:
        - Horizontal at -log10(p) = 1.29 (p ≈ 0.05)
        - Vertical at ±4% modification difference
    - X-axis range: -100% to +100%
    - Includes legend and grid for better readability
    
    This function is useful for detailed examination of individual chromosomes
    or creating publication-quality figures of specific genomic regions.
    """
    fig, ax1 = plt.subplots(1, 1, figsize=(8, 10))
    ax = ax1
    if chr != "":
        Final_analysis_df = Data_analyzed[Data_analyzed["chrom"] == chr]
    else:
        Final_analysis_df = Data_analyzed
    
    # Create masks
    blue_mask = (Final_analysis_df['mod_freq_diff'] <= -4) & (Final_analysis_df['padj'] < alpha)
    red_mask = (Final_analysis_df['mod_freq_diff'] >= 4) & (Final_analysis_df['padj'] < alpha)
    gray_mask = ~(blue_mask | red_mask)

    # Plot gray points
    ax.scatter(
        Final_analysis_df.loc[gray_mask, 'mod_freq_diff'],
        Final_analysis_df.loc[gray_mask, 'neg_log_p'],
        color='gray', alpha=0.5, label='Not significant'
    )

    # Plot blue points
    ax.scatter(
        Final_analysis_df.loc[blue_mask, 'mod_freq_diff'],
        Final_analysis_df.loc[blue_mask, 'neg_log_p'],
        color='blue', alpha=0.8, label=f"Significant decrease (< -{int(alpha*100)}%)"
    )

    # Annotate blue points
    for idx, row in Final_analysis_df[blue_mask].iterrows():
        ax.text(row['mod_freq_diff'], row['neg_log_p'], str(row['positions']), 
                fontsize=6, color='blue', ha='center', va='bottom')

    # Plot red points
    ax.scatter(
        Final_analysis_df.loc[red_mask, 'mod_freq_diff'],
        Final_analysis_df.loc[red_mask, 'neg_log_p'],
        color='red', alpha=0.8, label=f"Significant increase (> {int(alpha*100)}%)"
    )

    # Annotate red points
    for idx, row in Final_analysis_df[red_mask].iterrows():
        ax.text(row['mod_freq_diff'], row['neg_log_p'], str(row['positions']), 
                fontsize=6, color='red', ha='center', va='bottom')

    # Decorations
    ax.set_xlabel('modification frequency difference (%)', fontsize=8)
    ax.set_ylabel('-log10(p-adjusted)', fontsize=8)
    ax.set_title(chr, fontsize=10)
    ax.axhline(y=1.29, color='black', linestyle='--', linewidth=1)
    ax.axvline(x=4, color='black', linestyle='--', linewidth=1)
    ax.axvline(x=-4, color='black', linestyle='--', linewidth=1)
    ax.grid(True)
    ax.set_xlim(-100, 100)

    # Optional: add legend only for the first subplot
    ax.legend(fontsize=6)

    plt.tight_layout()
    return fig

def Convert_bed_to_df(bed_file):
    """
    Convert BED file intersected with GTF annotations to pandas DataFrame.
    
    This function processes the output from genomic intersection tools (like bedtools)
    that combine BED format genomic positions with GTF annotation information,
    parsing the combined data into a structured DataFrame.
    
    Parameters
    ----------
    bed_file : object
        File object or iterator containing intersected BED+GTF features.
        Each feature should have a .fields attribute containing the combined data.
        
    Returns
    -------
    pandas.DataFrame
        DataFrame with parsed BED and GTF information containing:
        - BED columns: 'chrom', 'start', 'end', 'strand', 'mod_type'
        - GTF columns: 'gtf_chrom', 'source', 'feature', 'gtf_start', 'gtf_end',
                      'score', 'strand', 'frame', 'attributes'
        - Parsed attributes: 'gene_id', 'gene_name' (and other GTF attributes)
        
    Notes
    -----
    - Assumes input contains 5 BED fields + 9 standard GTF fields
    - Parses GTF attributes field to extract gene_id, gene_name, etc.
    - GTF attributes are expected in format: key "value"; key "value"; ...
    - Useful for analyzing genomic modifications in the context of gene annotations
    - Handles the complex parsing of GTF attribute strings automatically
    
    Examples
    --------
    >>> # After running: bedtools intersect -a modifications.bed -b genes.gtf
    >>> intersected_df = Convert_bed_to_df(intersected_file)
    >>> print(intersected_df[['chrom', 'start', 'gene_name']].head())
    
    This function is typically used in genomic analysis pipelines where you need
    to combine modification data with gene annotation information.
    """
    # Convert each line (feature) into a list of fields
    data = [feature.fields for feature in bed_file]

    # If you know how many columns were in your original BED input,
    # you can separate your fields into: BED fields + GTF fields

    # Example: Original BED had 3 columns: chrom, start, end
    # GTF has 9 standard columns
    bed_cols = ['chrom', 'start', 'end','strand','mod_type']
    gtf_cols = [
        'gtf_chrom', 'source', 'feature', 'gtf_start', 'gtf_end',
        'score', 'strand', 'frame', 'attributes'
    ]

    # Combine into one DataFrame
    df = pd.DataFrame(data, columns=bed_cols + gtf_cols)

    # Optional: parse the GTF attributes to extract gene_id, gene_name
    def parse_attributes(attr_str):
        attrs = {}
        for item in attr_str.strip().split(";"):
            if item.strip():
                key, value = item.strip().split(" ", 1)
                attrs[key] = value.strip('"')
        return pd.Series(attrs)

    # Add gene_id, gene_name columns
    attributes_df = df['attributes'].apply(parse_attributes)
    df = pd.concat([df, attributes_df], axis=1)

    return df



def parse_gtf(
        filepath_or_buffer,
        split_attributes=True,
        features=None,
        ):
    # use a global string cache so that all strings get intern'd into
    # a single numbering system
    print("### Parse GTF ###")
    required_columns = [
    "seqname",
    "source",
    "feature",
    "start",
    "end",
    "score",
    "strand",
    "frame",
    "attributes"
    ]

    df = pd.read_csv(
        filepath_or_buffer,
        names=required_columns,  # force column names
        header=None,               # no header row
        sep="\t",                  # tab separator
        comment="#",               # lines starting with # are ignored
        na_values=".",
        dtype={
            "seqname": "string",
            "source": "string",
            "feature": "string",
            "start": "Int64",
            "end": "Int64",
            "score": "float64",
            "strand": "string",
            "frame": "string",
            "attributes": "string"
        }
    )

    # fill NaN values in "frame" with 0
    df["frame"] = df["frame"].fillna("0")
    # replace all double quotes with single quotes in "attribute"
    if features is not None:
        df["feature"] = df[df["feature"].isin(features)]
    if split_attributes:
        gene_ids = []
        gene_names = []
        gene_types = []
        for index,row in tqdm(df.iterrows(),total=df.shape[0]):
            attribute_list = row["attributes"].split(";")
            for element in attribute_list:
                if not len(element) >= 1:
                    continue
                if element[0] == " ":
                    element = element[1:]
                if not len(element.split(" ")) > 1:
                    continue
                attribute = element.split(" ")[0]
                value = element.split(" ")[1]
                if attribute == "gene_id":
                    gene_ids.append(value.replace('"',''))
                elif attribute == "gene_type":
                    gene_types.append(value.replace('"',''))
                elif attribute == "gene_name":
                    gene_names.append(value.replace('"',''))
        df["gene_id"] = gene_ids
        df["gene_type"] = gene_types
        df["gene_name"] = gene_names
    df = df.drop(columns="attributes")
    print("Begin with gene association")
    return df


def gtf_to_df(gtf_file:str):
    """
    Parse a GTF annotation file and convert to pandas DataFrame.
    
    This function reads a GTF (Gene Transfer Format) file and extracts gene-level
    annotations, returning a clean DataFrame suitable for genomic analysis.
    
    Parameters
    ----------
    gtf_file : str
        Path to the GTF annotation file (e.g., from GENCODE or Ensembl).
        
    Returns
    -------
    pandas.DataFrame
        DataFrame containing gene annotations with columns:
        - 'seqname': chromosome/sequence name
        - 'feature': annotation feature type (filtered to 'gene' only)
        - 'start': gene start position
        - 'end': gene end position
        - 'gene_id': unique gene identifier
        - 'gene_name': gene symbol/name
        - 'strand': strand information ('+' or '-')
        
    Notes
    -----
    - Only retains entries where feature == 'gene' (filters out transcripts, exons, etc.)
    - Uses gtfparse library for robust GTF parsing
    - Extracts essential columns needed for gene-level analysis
    - Gene coordinates are 1-based as per GTF specification
    
    Examples
    --------
    >>> genes_df = gtf_to_df("gencode.v44.annotation.gtf")
    >>> print(f"Loaded {len(genes_df)} genes")
    >>> print(genes_df.head())
    """
    gtf_file = os.path.abspath(gtf_file)
    gtf_df = parse_gtf(gtf_file)
    gtf_df = gtf_df[['seqname','feature','start','end','gene_id', 'gene_name', 'strand']]
    gtf_df = gtf_df[gtf_df['feature'] == 'gene']   
    return gtf_df