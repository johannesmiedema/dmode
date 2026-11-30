import logging
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import os
from sklearn.decomposition import PCA
from functools import reduce
import seaborn as sns
import umap

logger = logging.getLogger(__name__)
from scipy.stats import pearsonr
from scipy.ndimage import gaussian_filter1d
from matplotlib.offsetbox import AnchoredText
from dmode.utility import gtf_to_df, moddict, moddict_reverse, moddict_mapping, moddict_mapping_reverse
from tqdm import tqdm 
import polars as pl
import pyranges as pr
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import warnings


def prepare_gene_body_coverage(gtf_file):
    # --- Step 1: Load GTF ---
    gtf_df = gtf_to_df(gtf_file)
    if not isinstance(gtf_df, pl.DataFrame):
        gtf_df = pl.from_pandas(gtf_df)

    gtf_df = gtf_df.with_columns(
    ((pl.col("end") - pl.col("start")).abs() + 1).alias("length"))

    logger.info("Preparing gene body datasets")
    gtf_genes = gtf_df.filter(pl.col("feature") == "gene")
    gtf_trans = gtf_df.filter(pl.col("feature") == "transcript")
    gtf_CDS = gtf_df.filter(pl.col("feature") == "CDS")
    gtf_UTRs = gtf_df.filter(pl.col("feature") == "UTR")

    # --- Step 2: MANE and protein coding selection ---
    logger.info("Finding MANE transcripts and protein-coding genes")

    # MANE_Select transcripts
    gtf_trans_mane = gtf_trans.filter(
        pl.col("tags").str.contains("MANE_Select")
    )

    # Protein coding genes
    genes_pc = gtf_genes.filter(pl.col("gene_type") == "protein_coding")

    # Find protein-coding genes without MANE transcript
    mane_gene_ids = set(gtf_trans_mane["gene_id"].to_list())
    missing_genes = genes_pc.filter(~pl.col("gene_id").is_in(mane_gene_ids))

    # Collect missing genes and add canonical or first transcript
    new_mane_rows = []
    for gid in tqdm(missing_genes["gene_id"].to_list()):
        tset = gtf_trans.filter(pl.col("gene_id") == gid)
        if tset.height == 0:
            continue

        canon = tset.filter(pl.col("tags").str.contains("Ensembl_canonical"))
        new_mane_rows.append(canon if canon.height > 0 else tset.head(1))

    if new_mane_rows:
        gtf_trans_mane = pl.concat([gtf_trans_mane, *new_mane_rows], how="vertical")

    # --- Step 3: Merge CDS and UTRs for selected transcripts ---
    merged_CDS = gtf_CDS.filter(pl.col("transcript_id").is_in(gtf_trans_mane["transcript_id"]))
    merged_UTR = gtf_UTRs.filter(pl.col("transcript_id").is_in(gtf_trans_mane["transcript_id"]))

    logger.info("Annotating 5' and 3' UTRs")

    # Combine CDS + UTR
    all_feats = pl.concat([merged_CDS, merged_UTR], how="vertical").with_columns(
        pl.col("feature").fill_null("UTR")
    )

    # --- Step 4: Annotate transcripts efficiently ---
    def annotate_transcript(df: pl.DataFrame) -> pl.DataFrame:
        if df.height == 0:
            # Return empty DataFrame with expected schema
            schema = {
                "seqname": pl.Utf8,
                "feature": pl.Utf8,
                "start": pl.Int64,
                "end": pl.Int64,
                "gene_id": pl.Utf8,
                "gene_name": pl.Utf8,
                "gene_type": pl.Utf8,
                "transcript_id": pl.Utf8,
                "transcript_name": pl.Utf8,
                "strand": pl.Utf8,
                "exon_id": pl.Utf8,
                "exon_number": pl.Utf8,
                "tags": pl.Utf8,
                "length": pl.Int64,
                "feature_end": pl.Int64,
                "feature_start": pl.Int64
            }
            return pl.DataFrame(schema=schema)

        strand = df["strand"][0]
        CDS = df.filter(pl.col("feature") == "CDS")
        UTR = df.filter(pl.col("feature") == "UTR")

        if CDS.height == 0 or UTR.height == 0:
            # Still return empty DataFrame with all columns
            schema = {k: df.schema[k] for k in df.schema.keys()}
            schema["feature_end"] = pl.Int64
            schema["feature_start"] = pl.Int64
            return pl.DataFrame(schema=schema)

        CDS_start = CDS["start"].min()
        CDS_end = CDS["end"].max()

        # Assign 5'/3' UTRs
        if strand == "+":
            UTR = UTR.with_columns(
                pl.when(pl.col("end") <= CDS_start)
                .then(pl.lit("5'UTR"))
                .when(pl.col("start") >= CDS_end)
                .then(pl.lit("3'UTR"))
                .otherwise(pl.col("feature"))
                .alias("feature")
            )
        else:
            UTR = UTR.with_columns(
                pl.when(pl.col("end") <= CDS_start)
                .then(pl.lit("3'UTR"))
                .when(pl.col("start") >= CDS_end)
                .then(pl.lit("5'UTR"))
                .otherwise(pl.col("feature"))
                .alias("feature")
            )

        comp = pl.concat([CDS, UTR], how="vertical").sort("start")
        comp = comp.with_columns([
            pl.col("length").cum_sum().alias("feature_end"),
            (pl.col("length").cum_sum() - pl.col("length") + 1).alias("feature_start")
        ])
        return comp

    # Apply annotation per transcript
    logger.info("Concatenating and annotating transcript features")
    gene_body_df = (
    all_feats
    .group_by("transcript_id", maintain_order=True)
    .map_groups(annotate_transcript)
    )
    return gtf_df, gene_body_df


def metagene_stacked_barplot(df):
    #Set ticklabel format to prevent scietific numbering on y axis
    #plt.ticklabel_format(style='plain', axis='both')
    # Catch warnings during plotting and calculations
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # --- Create consistent color mapping for features ---
        features = np.unique(df["Feature"])
        cmap = plt.get_cmap("tab20", len(features)) # categorical colormap
        color_map = {feature: cmap(i) for i, feature in enumerate(features)}

        # --------------------------
        # 1. Per-sample barplots
        # --------------------------
        sample_df = df.with_columns((pl.col("count") / pl.sum("count").over("Sample")).alias("Relative_count"))
        bottom = {sample: 0 for sample in np.unique(sample_df["Sample"])}
        relative_bottom = {sample: 0 for sample in np.unique(sample_df["Sample"])}
        
        sample_df = sample_df.sort("Feature")

        fig, (ax, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(10, 10))

        seen_features = set()

        for sample, feature, count, relative_count in zip(sample_df["Sample"], sample_df["Feature"], sample_df["count"], sample_df["Relative_count"]):
            color = color_map[feature]
            label = feature if feature not in seen_features else None  # only label once
            ax.bar(sample, count, label=label, bottom=bottom[sample], color=color)
            ax2.bar(sample, relative_count, label=label, bottom=relative_bottom[sample], color=color)
            bottom[sample] += count
            relative_bottom[sample] += relative_count
            seen_features.add(feature)

        ax2.legend(bbox_to_anchor=(1.01, 1))
        ax.set_ylabel("Absolute modification site abundance")
        ax2.set_ylabel("Relative modification site abundance")
        ax.set_xlabel("Sample")
        ax2.set_xlabel("Sample")
        ax.tick_params(axis='both', which='major', labelsize=10)
        ax.tick_params(axis='both', which='minor', labelsize=10)
        ax2.tick_params(axis='both', which='major', labelsize=10)
        ax2.tick_params(axis='both', which='minor', labelsize=10)
        # --------------------------
        # 2. Per-condition barplots
        # --------------------------
        # First aggregate per group
        condition_df = (
            df.group_by(["Condition", "Feature"])
            .agg(pl.col("count").sum().alias("count"))
        )

        # Then compute relative counts by Condition
        condition_df = condition_df.with_columns(
            (pl.col("count") / pl.sum("count").over("Condition")).alias("Relative_count")
        )

        condition_df = condition_df.sort("Feature")
        bottom = {cond: 0 for cond in np.unique(condition_df["Condition"])}
        relative_bottom = {cond: 0 for cond in np.unique(condition_df["Condition"])}

        fig2, (ax, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(15, 15))

        seen_features = set()

        for condition, feature, count, relative_count in zip(condition_df["Condition"], condition_df["Feature"], condition_df["count"], condition_df["Relative_count"]):
            color = color_map[feature]
            label = feature if feature not in seen_features else None
            ax.bar(condition, count, label=label, bottom=bottom[condition], color=color)
            ax2.bar(condition, relative_count, label=label, bottom=relative_bottom[condition], color=color)
            bottom[condition] += count
            relative_bottom[condition] += relative_count
            seen_features.add(feature)

        ax2.legend(bbox_to_anchor=(1.01, 1))
        ax.set_ylabel("Absolute modification site abundance")
        ax2.set_ylabel("Relative modification site abundance")
        ax.set_xlabel("Condition")
        ax2.set_xlabel("Condition")
        ax.tick_params(axis='both', which='major', labelsize=10)
        ax.tick_params(axis='both', which='minor', labelsize=10)
        ax2.tick_params(axis='both', which='major', labelsize=10)
        ax2.tick_params(axis='both', which='minor', labelsize=10)
        plt.tight_layout()
        return fig, fig2

def smooth_by_region(values, UTR5_dim, CDS_dim, UTR3_dim, sigma, across_regions=False):
    """Gaussian smoothing of a metagene curve.

    sigma is the standard deviation of the Gaussian in bins (0 = no smoothing).
    across_regions=False (default): each region (5'UTR, CDS, 3'UTR) is smoothed
    on its own, with reflected edges, so signal never leaks across region
    boundaries and the total of each region is preserved.
    across_regions=True: the whole concatenated curve is smoothed in one pass.
    The curve is continuous across the start and stop codon, but peaks next to
    a boundary spread into the neighbouring region and region totals change
    slightly (the overall total is preserved).
    """
    if not sigma or sigma <= 0:
        return values
    values = np.asarray(values, dtype=float)
    if across_regions:
        return gaussian_filter1d(values, sigma=sigma, mode="reflect")
    out = values.copy()
    start = 0
    for dim in (UTR5_dim, CDS_dim, UTR3_dim):
        out[start:start + dim] = gaussian_filter1d(values[start:start + dim], sigma=sigma, mode="reflect")
        start += dim
    return out


def metagene_modification_distribution_plot(df, gene_body_df, conditions, UTR5_dim = 50, UTR3_dim = 50, CDS_dim = 100, 
                                            normalization = "max", gene_id = "", mod_type="", coverage_filter = 0, 
                                            count_type="inclusive", smoothing = 0, smooth_across_regions = False):
    #fig,(ax, ax2) = plt.subplots(nrows = 2, ncols= 1,figsize=(10,10))
    fig,ax = plt.subplots(nrows = 1, ncols= 1)
    df = df.sort("Gene_id")
    if gene_id != "":
        df = df.filter(pl.col("Gene_id") == gene_id)
    if mod_type != "":
        mod_type = moddict_mapping(mod_type)
        df = df.filter(pl.col("Modified_base_code") == mod_type)
    df = df.filter((pl.col("Nvalid_cov") + pl.col("Nnocall")) >= coverage_filter)

    if mod_type == "":
        mod_string = "all"
    else:
        mod_string = mod_type
    for condition in tqdm(np.unique(conditions), total=len(np.unique(conditions))):
        logger.info(f"Run {mod_string} analysis for {condition}")
        all_counter = 0
        all_combined_counter = np.zeros(UTR5_dim + CDS_dim + UTR3_dim)
        all_combined_coverage_counter = np.zeros(UTR5_dim + CDS_dim + UTR3_dim)
        for gene_id in tqdm(np.unique(df["Gene_id"]),total = len(np.unique(df["Gene_id"]))):
            transcript_id = df.filter(pl.col("Gene_id") == gene_id)["Transcript_id"][0]
            strandedness = df.filter(pl.col("Gene_id") == gene_id)["Strand"][0]
            condition_df = df.filter((pl.col("Condition") == condition) & (pl.col("Gene_id") == gene_id))
            temp_gene_body = gene_body_df.filter(pl.col("Transcript_id") == transcript_id).sort("Start")
            try:
                if strandedness == "-":
                    UTR5_length = int(temp_gene_body.filter(pl.col("Feature") == "5'UTR").select(pl.col("End").max())[0,0] - temp_gene_body.filter(pl.col("Feature") == "5'UTR").select(pl.col("Start").min())[0,0] + 1)
                    CDS_length = int(temp_gene_body.filter(pl.col("Feature") == "CDS").select(pl.col("End").max())[0,0] - temp_gene_body.filter(pl.col("Feature") == "CDS").select(pl.col("Start").min())[0,0] + 1)
                    UTR3_length = int(temp_gene_body.filter(pl.col("Feature") == "3'UTR").select(pl.col("End").max())[0,0] - temp_gene_body.filter(pl.col("Feature") == "3'UTR").select(pl.col("Start").min())[0,0] + 1)

                    minuend_UTR5 = int(temp_gene_body.filter(pl.col("Feature") == "5'UTR").select(pl.col("End").max())[0,0])
                    minuend_CDS = int(temp_gene_body.filter(pl.col("Feature") == "CDS").select(pl.col("End").max())[0,0])
                    minuend_UTR3 = int(temp_gene_body.filter(pl.col("Feature") == "3'UTR").select(pl.col("End").max())[0,0])
                    exon_UTR5_boundaries = (
                        temp_gene_body
                            .filter(pl.col("Feature") == "5'UTR")
                            .select([
                                (((minuend_UTR5 - (pl.col("End"))) / UTR5_length) * UTR5_dim).alias("utr5_end"),
                                (((minuend_UTR5 - (pl.col("Start"))) / UTR5_length) * UTR5_dim).alias("utr5_start"),
                            ])
                            .rows()
                    )               
                    exon_CDS_boundaries = (
                        temp_gene_body
                            .filter(pl.col("Feature") == "CDS")
                            .select([
                                ((((minuend_CDS - (pl.col("End"))) / CDS_length) * CDS_dim) + UTR5_dim).alias("cds_end"),
                                ((((minuend_CDS - (pl.col("Start"))) / CDS_length) * CDS_dim) + UTR5_dim).alias("cds_start"),
                            ])
                            .rows()               
                    )
                    exon_UTR3_boundaries = (
                        temp_gene_body
                            .filter(pl.col("Feature") == "3'UTR")
                            .select([
                                ((((minuend_UTR3 - (pl.col("End"))) / UTR3_length) * UTR3_dim) + UTR5_dim + CDS_dim).alias("utr3_end"),
                                ((((minuend_UTR3 - (pl.col("Start"))) / UTR3_length) * UTR3_dim) + UTR5_dim + CDS_dim).alias("utr3_start"),
                            ])
                            .rows()               
                    )      

                elif strandedness == "+":
                    UTR5_length = int(temp_gene_body.filter(pl.col("Feature") == "5'UTR").select(pl.col("End").max())[0,0] - temp_gene_body.filter(pl.col("Feature") == "5'UTR").select(pl.col("Start").min())[0,0] + 1)
                    CDS_length = int(temp_gene_body.filter(pl.col("Feature") == "CDS").select(pl.col("End").max())[0,0] - temp_gene_body.filter(pl.col("Feature") == "CDS").select(pl.col("Start").min())[0,0] + 1)
                    UTR3_length = int(temp_gene_body.filter(pl.col("Feature") == "3'UTR").select(pl.col("End").max())[0,0] - temp_gene_body.filter(pl.col("Feature") == "3'UTR").select(pl.col("Start").min())[0,0] + 1)
                    
                    subtrahend_UTR5 = int(temp_gene_body.filter(pl.col("Feature") == "5'UTR").select(pl.col("Start").min())[0,0])
                    subtrahend_CDS = int(temp_gene_body.filter(pl.col("Feature") == "CDS").select(pl.col("Start").min())[0,0])
                    subtrahend_UTR3 = int(temp_gene_body.filter(pl.col("Feature") == "3'UTR").select(pl.col("Start").min())[0,0])

                    exon_UTR5_boundaries = (
                        temp_gene_body
                            .filter(pl.col("Feature") == "5'UTR")
                            .select([
                                ((((pl.col("Start") - subtrahend_UTR5)) / UTR5_length) * UTR5_dim).alias("utr5_start"),
                                ((((pl.col("End") - subtrahend_UTR5)) / UTR5_length) * UTR5_dim).alias("utr5_end"),
                            ])
                            .rows()
                    )               
                    exon_CDS_boundaries = (
                        temp_gene_body
                            .filter(pl.col("Feature") == "CDS")
                            .select([
                                (((((pl.col("Start") - subtrahend_CDS)) / CDS_length) * CDS_dim) + UTR5_dim).alias("cds_start"),
                                (((((pl.col("End") - subtrahend_CDS)) / CDS_length) * CDS_dim) + UTR5_dim).alias("cds_end"),
                            ])
                            .rows()               
                    )
                    exon_UTR3_boundaries = (
                        temp_gene_body
                            .filter(pl.col("Feature") == "3'UTR")
                            .select([
                                (((((pl.col("Start") - subtrahend_UTR3)) / UTR3_length) * UTR3_dim) + UTR5_dim + CDS_dim).alias("utr3_start"),
                                (((((pl.col("End") - subtrahend_UTR3)) / UTR3_length) * UTR3_dim) + UTR5_dim + CDS_dim).alias("utr3_end"),
                            ])
                            .rows()
                    )
            except TypeError:
                continue
            #Collect unique exon boundaries and sort by ascending start positions
            exon_UTR5_boundaries = [(int(i),int(j)) for i,j in sorted(set(exon_UTR5_boundaries), key=lambda x: x[0])]
            exon_CDS_boundaries = [(int(i),int(j)) for i,j in sorted(set(exon_CDS_boundaries), key=lambda x: x[0])]
            exon_UTR3_boundaries = [(int(i),int(j)) for i,j in sorted(set(exon_UTR3_boundaries), key=lambda x: x[0])]
            # print(strandedness)
            # print("UTR5")
            # print(exon_UTR5_boundaries)
            # print("CDS")
            # print(exon_CDS_boundaries)
            # print("UTR3")
            # print(exon_UTR3_boundaries)
            if condition_df.height == 0:
                continue
            single_counter = np.zeros(UTR5_dim + CDS_dim + UTR3_dim)
            single_coverage_counter = np.zeros(UTR5_dim + CDS_dim + UTR3_dim)
            last_sample = str(condition_df["Sample"][0])
            for row in condition_df.iter_rows(named=True):
                #Extract relevant info from row
                feature = row["Feature"]
                start_mod = row["Start"]
                start_gene = row["Start_gene"]
                end_gene = row["End_gene"]
                start_full_body = row["Start_full_body"]
                end_full_body = row["End_full_body"]
                nvalid = row["Nvalid_cov"]
                nnocall = row["Nnocall"]
                sample = row["Sample"]
                fail = row["Nfail"]
                strand = row["Strand"]
                coverage = nvalid + nnocall + fail 
                if strand == "-":
                    ##########################################################
                    ## Example of reverse strand adjustment                  #
                    ## Reads are mapped 5' to 3' on the forward strand       # 
                    ## 3'UTR has lower coordinates than CDS and 5'UTR        #
                    ## Thus, need to invert positions                        # 
                    ## The end of 5'UTR must become position 0 and           #
                    ## the start of 3'UTR the full length of the gene body   #
                    ## 950 -- 5'UTR -- mod at 1000 -- 1200                   #
                    ## Mod position -> 1200 - 1000 == 200                    #
                    ## 5'UTR start -> 0 or (1200 - 1200)                     #
                    ## 5'UTR end -> 1200 - 950 == 250                        #
                    ##########################################################
                    #Prepare copies of values
                    end_full_body_temp = int(end_full_body)
                    start_full_body_temp = int(start_full_body)
                    start_mod_temp = int(start_mod)
                    start_gene_temp = int(start_gene)
                    end_gene_temp = int(end_gene)
                    #Change values
                    end_full_body = end_full_body_temp - start_full_body_temp
                    start_full_body = 0
                    start_mod = end_full_body_temp - start_mod_temp
                    start_gene = end_full_body_temp - start_gene_temp
                    end_gene = end_full_body_temp - end_gene_temp
                    length = end_full_body_temp - start_full_body_temp
                    
                elif strand == "+":
                    ######################################################
                    ## Example of forward strand adjustment              #
                    ## Reads are mapped 5' to 3' on the forward strand   #
                    ## 5'UTR has lower coordinates than CDS and 3'UTR    #
                    ## Thus, need to shift positions to start at 0       #
                    ## 100 -- mod at 300 -- 5'UTR -- 350                 #
                    ## Mod position -> 300 - 100 == 200                  #
                    ## 5'UTR start -> 0 or (100 - 100)                   # 
                    ## 5'UTR end -> 350 - 100 == 250                     #
                    ######################################################
                    #Prepare copies of values
                    end_full_body_temp = int(end_full_body)
                    start_full_body_temp = int(start_full_body)
                    start_mod_temp = int(start_mod)
                    start_gene_temp = int(start_gene)
                    end_gene_temp = int(end_gene)
                    end_full_body = end_full_body_temp - start_full_body_temp
                    #Change values
                    start_full_body = 0
                    start_mod = start_mod_temp - start_full_body_temp
                    start_gene = start_gene_temp - start_full_body_temp
                    end_gene = end_gene_temp - start_full_body_temp
                    length = end_full_body_temp - start_full_body_temp

                #Positions were adjusted, now proceed as normal
                rel_position = ((start_mod - start_full_body) / (length))
                rel_exon_start = ((start_gene - start_full_body) / (length))
                rel_exon_end = ((end_gene - start_full_body) / (length))

                #Define shift for concatenated array (5'UTR, CDS, 3'UTR)
                #if count_type == "inclusive":
                if feature == "5'UTR":
                    shift = 0
                    dim = UTR5_dim
                elif feature == "CDS":
                    shift = UTR5_dim
                    dim = CDS_dim
                elif feature == "3'UTR":
                    shift = UTR5_dim + CDS_dim
                    dim = UTR3_dim
                
                # Augment modification counter arrays
                single_counter[shift + min(max(int(rel_position * dim),0), dim-1)] += 1
                if single_coverage_counter[shift + min(max(int(rel_position * dim),0), dim-1)] == 0 or last_sample != sample:
                    last_sample = sample
                    single_coverage_counter[shift + min(max(int(rel_position * dim),0), dim-1)] += coverage
                exon_start = shift + min(max(int(rel_exon_start * dim),0), dim-1)
                exon_end = shift + min(max(int(rel_exon_end * dim), 0), dim-1)
  
            if count_type == "exclusive":
                UTR5_split_counter = []
                UTR5_split_coverage_counter = []
                for exon in exon_UTR5_boundaries:
                    exon_start = exon[0]
                    exon_end = exon[1]
                    UTR5_split_counter  = UTR5_split_counter + list(single_counter[exon_start:exon_end + 1])
                    UTR5_split_coverage_counter = UTR5_split_coverage_counter + list(single_coverage_counter[exon_start:exon_end + 1])
                original_size = np.linspace(0, 1, num=len(UTR5_split_counter))
                target_size = np.linspace(0, 1, num=UTR5_dim)
                if len(UTR5_split_counter) == 0:
                    UTR5_split_counter = [0] * UTR5_dim
                    UTR5_split_coverage_counter = [0] * UTR5_dim
                    single_counter[0:UTR5_dim] = UTR5_split_counter
                    single_coverage_counter[0:UTR5_dim] = UTR5_split_coverage_counter 
                else:
                    UTR5_split_counter  = np.interp(target_size, original_size, UTR5_split_counter)
                    UTR5_split_coverage_counter = np.interp(target_size, original_size, UTR5_split_coverage_counter)
                    single_counter[0:UTR5_dim] = UTR5_split_counter 
                    single_coverage_counter[0:UTR5_dim] = UTR5_split_coverage_counter 
                    
                CDS_split_counter = []
                CDS_split_coverage_counter = []
                for exon in exon_CDS_boundaries:
                    exon_start = exon[0]
                    exon_end = exon[1]
                    CDS_split_counter = CDS_split_counter + list(single_counter[exon_start:exon_end + 1])
                    CDS_split_coverage_counter = CDS_split_coverage_counter + list(single_coverage_counter[exon_start:exon_end + 1])
                    
                original_size = np.linspace(0, 1, num=len(CDS_split_counter))
                target_size = np.linspace(0, 1, num=CDS_dim)
                if len(CDS_split_counter) == 0:
                    CDS_split_counter = [0]*CDS_dim
                    CDS_split_coverage_counter = [0]*CDS_dim
                    single_counter[UTR5_dim:UTR5_dim + CDS_dim] = CDS_split_counter
                    single_coverage_counter[UTR5_dim:UTR5_dim + CDS_dim] = CDS_split_coverage_counter 
                else:
                    CDS_split_counter = np.interp(target_size, original_size, CDS_split_counter)
                    CDS_split_coverage_counter = np.interp(target_size, original_size, CDS_split_coverage_counter)
                    single_counter[UTR5_dim:UTR5_dim + CDS_dim] = CDS_split_counter
                    single_coverage_counter[UTR5_dim:UTR5_dim + CDS_dim] = CDS_split_coverage_counter     
                    
                UTR3_split_counter = []
                UTR3_split_coverage_counter = []
                if len(exon_UTR3_boundaries) == 0:
                    continue
                for exon in exon_UTR3_boundaries:
                    exon_start = exon[0]
                    exon_end = exon[1]
                    UTR3_split_counter  = UTR3_split_counter  + list(single_counter[exon_start:exon_end + 1])
                    UTR3_split_coverage_counter = UTR3_split_coverage_counter + list(single_coverage_counter[exon_start:exon_end + 1])
                original_size = np.linspace(0, 1, num=len(UTR3_split_counter ))
                target_size = np.linspace(0, 1, num=UTR3_dim)
                if len(UTR3_split_counter) == 0:
                    UTR3_split_counter = [0]*UTR3_dim
                    UTR3_split_coverage_counter = [0]*UTR3_dim
                    single_counter[UTR5_dim + CDS_dim:UTR5_dim + CDS_dim + UTR3_dim] = UTR3_split_counter 
                    single_coverage_counter[UTR5_dim + CDS_dim:UTR5_dim + CDS_dim + UTR3_dim] = UTR3_split_coverage_counter  
                else:
                    UTR3_split_counter  = np.interp(target_size, original_size, UTR3_split_counter )
                    UTR3_split_coverage_counter = np.interp(target_size, original_size, UTR3_split_coverage_counter)
                    single_counter[UTR5_dim + CDS_dim:UTR5_dim + CDS_dim + UTR3_dim] = UTR3_split_counter 
                    single_coverage_counter[UTR5_dim + CDS_dim:UTR5_dim + CDS_dim + UTR3_dim] = UTR3_split_coverage_counter    

            # Normalize single counters
            if normalization == "max":
                single_counter_max = max(single_counter)
                single_coverage_counter_max = max(single_coverage_counter)
            elif normalization == "sum":
                single_counter_max = sum(single_counter)
                single_coverage_counter_max = sum(single_coverage_counter)
            elif normalization == "mean":
                single_counter_max = np.mean(np.array(single_counter)) 
                single_coverage_counter_max = np.mean(np.array(single_coverage_counter))
            elif normalization == "density":
                # Site-weighted: no per-gene normalisation, raw counts are summed
                # over genes and divided by the total number of sites after the loop
                single_counter_max = 1
                single_coverage_counter_max = 1
            else:
                raise ValueError("normalization must be 'max', 'sum', 'mean' or 'density'")

            if sum(single_counter) == 0:
                continue
            if not single_counter_max == 0 and not single_coverage_counter_max == 0:
                relative_combined_counter = np.array(single_counter) / single_counter_max
                relative_combined_coverage_counter = np.array(single_coverage_counter) / single_coverage_counter_max
                all_combined_counter = np.array(all_combined_counter) + np.array(relative_combined_counter)
                all_combined_coverage_counter = np.array(all_combined_coverage_counter) + np.array(relative_combined_coverage_counter)
                all_counter += 1
            else:
                continue

        if normalization == "density":
            # Fraction of all sites of this condition in each bin (sums to 1)
            relative_all_combined_counter = all_combined_counter / all_combined_counter.sum()
            relative_all_combined_coverage_counter = all_combined_coverage_counter / all_combined_coverage_counter.sum()
        else:
            relative_all_combined_counter = all_combined_counter / all_counter
            relative_all_combined_coverage_counter = all_combined_coverage_counter / all_counter
        relative_all_combined_counter = smooth_by_region(relative_all_combined_counter, UTR5_dim, CDS_dim, UTR3_dim, smoothing, smooth_across_regions)
        relative_all_combined_coverage_counter = smooth_by_region(relative_all_combined_coverage_counter, UTR5_dim, CDS_dim, UTR3_dim, smoothing, smooth_across_regions)


        ax.plot([i for i in range(len(relative_all_combined_counter))],relative_all_combined_counter, label = condition)
        #ax2.plot([i for i in range(len(relative_all_combined_coverage_counter))],relative_all_combined_coverage_counter, label = condition)

    
    
    # Vertical lines for boundaries
    ax.axvline(x=UTR5_dim - 1, color='black', linestyle='--', linewidth=1)
    ax.axvline(x=UTR5_dim + CDS_dim - 1, color='black', linestyle='--', linewidth=1)
    #ax2.axvline(x=UTR5_dim - 1, color='black', linestyle='--', linewidth=1)
    #ax2.axvline(x=UTR5_dim + CDS_dim - 1, color='black', linestyle='--', linewidth=1)

    # Add region labels on x-axis
    ax.set_xticks([
        UTR5_dim / 2,                             # middle of 5′UTR
        UTR5_dim + CDS_dim / 2,                   # middle of CDS
        UTR5_dim + CDS_dim + UTR3_dim / 2         # middle of 3′UTR
    ])
    #ax2.set_xticks([
    #    UTR5_dim / 2,                             # middle of 5′UTR
    #    UTR5_dim + CDS_dim / 2,                   # middle of CDS
    #    UTR5_dim + CDS_dim + UTR3_dim / 2         # middle of 3′UTR
    #])
    
    ax.set_xticklabels(["5′UTR", "CDS", "3′UTR"])
    #ax2.set_xticklabels(["5′UTR", "CDS", "3′UTR"])

    # Optional: extend x-limits to fit the labels nicely
    total_length = UTR5_dim + CDS_dim + UTR3_dim
    #if normalization == "max" or normalization == "sum":
    #    ax.set_ylim(0,1)
    #    ax2.set_ylim(0,1)
    ax.set_xlim(0,total_length)
    #ax2.set_xlim(0, total_length)
    if normalization == "max":
        ax.set_ylabel("Min/max norm. mod. site abundance")
    elif normalization == "mean":
        ax.set_ylabel("Mean mod. site abundance")
    elif normalization == "sum":
        ax.set_ylabel("Density")
    elif normalization == "density":
        ax.set_ylabel("Density")
    #ax2.set_ylabel("Relative coverage at modification sites")

    # Legend
    ax.legend(bbox_to_anchor=(1.01, 1))

    plt.tight_layout()
    return fig


def metagene_body_coverage(gtf_df, gene_body_df, data_files, conditions, samplenames, 
                           normalization="max", coverage_filter=0, mod_type="", gene_id="", 
                           output_folder="", smoothing=2, smooth_across_regions=True, freq_filter=0,
                           metagene_bins=(20, 20, 20), exact_smoothing=1):
    exon_table = build_spliced_exon_table(gene_body_df)
    exact_sites = []
    # Keep only necessary columns to reduce memory
    gene_body_df = gene_body_df.select([
        "seqname", "start", "end", "feature", "strand",
        "gene_id", "gene_name", "gene_type", "transcript_id","feature_start", "feature_end"
    ])
    
    gene_body_df.columns = [
        "Chromosome", "Start", "End", "Feature", "Strand",
        "Gene_id", "Gene_name", "Gene_type", "Transcript_id", "Feature_start", "Feature_end"
    ]

    # GTF starts are 1-based inclusive; pyranges (like the modkit BED) is 0-based half-open
    gene_body_df = gene_body_df.with_columns(pl.col("Start") - 1)

    # Convert gene body data to PyRanges (efficient interval representation)
    gene_body_pr = pr.PyRanges(
        gene_body_df.to_pandas()

    )

    #For forward strand genes, get min start and max end per gene
    full_gene_body_df = (
        gene_body_df.group_by(["Gene_id","Feature"])
        .agg(
            [
                pl.col("Chromosome").first().alias("Chromosome"),
                pl.col("Start").min(),
                pl.col("End").max()
            ]
        )
    )
    
    
    full_gene_body_pr = pr.PyRanges(
        full_gene_body_df.to_pandas()
    )


    results = []
    feature_distributions = []
    logger.info("Extracting modkit data and intersecting with gene body features")
    for data_file, condition, sample in tqdm(zip(data_files, conditions, samplenames), total= len(data_files)):
        modkit_df = pl.read_csv(
            data_file,
            separator="\t",
            has_header=False,
            new_columns=[
                "Chromosome", "Start", "End", "Modified_base_code",
                "Score", "Strand", "Start2", "End2", "Color",
                "Nvalid_cov", "Fraction_modified", "Nmod",
                "Ncanonical", "Nother_mod", "Ndelete",
                "Nfail", "Ndiff", "Nnocall"
            ],
        ).drop("Start2","End2","Color","Score","Ncanonical","Nother_mod","Ndelete","Ndiff")
        # Convert modification data to PyRanges
        modkit_pr = pr.PyRanges(
            modkit_df.to_pandas()
        )

        # Efficient genomic overlap join
        overlap_pr = modkit_pr.join(gene_body_pr, strandedness="same", suffix="_gene")
        overlap_pr = overlap_pr.join(full_gene_body_pr, suffix="_full_body")

        # Convert back to Polars DataFrame. full_gene_body_pr has no strand and spans whole genomic
        # regions, so the second join also hits every other gene/feature whose span contains the
        # site (overlapping and nested genes). Keep only the span of the site's own gene and feature.
        overlap_df = pl.DataFrame(overlap_pr.df)
        overlap_df = overlap_df.with_columns([overlap_df[c].cast(pl.Utf8) for c in overlap_df.columns if overlap_df[c].dtype == pl.Categorical])
        overlap_df = overlap_df.filter((pl.col("Gene_id") == pl.col("Gene_id_full_body")) &
                                       (pl.col("Feature") == pl.col("Feature_full_body")))

        # Sites for the exact (spliced-coordinate) exon-only metagene
        ex = modkit_df
        if mod_type != "":
            ex = ex.filter(pl.col("Modified_base_code").cast(pl.Utf8) == str(moddict_mapping(mod_type)))
        ex = ex.filter(((pl.col("Nvalid_cov") + pl.col("Nnocall")) >= int(coverage_filter)) &
                       (pl.col("Fraction_modified") >= float(freq_filter)))
        exact_sites.append(ex.select(["Chromosome", "Start", "Strand"]).with_columns(
            [pl.lit(condition).alias("Condition"), pl.lit(sample).alias("Sample")]))

        # Compute relative positions on template
        overlap_df = overlap_df.with_columns([
            (pl.col("Start") - pl.col("Start_gene")).alias("Start_on_template"),
            (pl.col("End") - pl.col("Start_gene")).alias("End_on_template"),
            pl.lit(condition).alias("Condition"),
            pl.lit(sample).alias("Sample")
        ])
        
        
        feature_value_counts_df = overlap_df.with_columns(
            (pl.col("Chromosome") + ":" +
            pl.col("Start").cast(pl.Utf8) + ":" +
            pl.col("End").cast(pl.Utf8) + ":" +
            pl.col("Modified_base_code")
            ).alias("Position_token")
        )
        feature_value_counts_df = feature_value_counts_df.unique(subset=["Position_token"], keep="first")
        feature_value_counts_df = feature_value_counts_df.group_by(["Sample","Feature"]).count()
        feature_value_counts_df = feature_value_counts_df.with_columns(pl.lit(condition).alias("Condition"))
        feature_distributions.append(feature_value_counts_df)
        results.append(overlap_df)

    # Concatenate all results
    results = [df.with_columns([df[col].cast(pl.Utf8) for col in df.columns if df[col].dtype == pl.Categorical]) for df in results]
    feature_distributions = [df.with_columns([df[col].cast(pl.Utf8) for col in df.columns if df[col].dtype == pl.Categorical]) for df in feature_distributions]
    interpolated_transcripts_df = pl.concat(results)
    interpolated_transcripts_df = interpolated_transcripts_df.with_columns(
         (pl.col("Chromosome") + ":" +
          pl.col("Start").cast(pl.Utf8) + ":" +
          pl.col("End").cast(pl.Utf8) + ":" +
          pl.col("Modified_base_code")
         ).alias("Position_token")
     )

    feature_distribution_df = pl.concat(feature_distributions)
    fig, fig2 = metagene_stacked_barplot(feature_distribution_df)
    #Intronic regions included
    fig3 = metagene_modification_distribution_plot(interpolated_transcripts_df, gene_body_df, conditions, UTR5_dim = 50, UTR3_dim = 50, CDS_dim = 100, 
                                                   normalization = normalization, coverage_filter= coverage_filter, gene_id=gene_id, mod_type=mod_type, 
                                                   count_type="inclusive", smoothing=smoothing, smooth_across_regions=smooth_across_regions)
    #Exonic regions only: exact positions on the spliced transcript (replaces the bin-level intron removal)
    exact = pl.concat(exact_sites).with_columns(pl.col("Chromosome").cast(pl.Utf8))
    if gene_id != "":
        exact_mapped = map_sites_to_metagene(exact, exon_table.filter(pl.col("Gene_id") == gene_id))
    else:
        exact_mapped = map_sites_to_metagene(exact, exon_table)
    fig4, exact_profiles = metagene_exact_condition_plot(exact_mapped, bins=metagene_bins, smoothing=exact_smoothing,
                                                         smooth_across_regions=smooth_across_regions,
                                                         title=f"{moddict_mapping_reverse(mod_type)} sites" if mod_type else "all modification sites")
    if output_folder != "":  
        if not os.path.exists(os.path.join(output_folder,f"statistics")):
            os.makedirs(os.path.join(output_folder,f"statistics"), exist_ok=True)

        mod_type_converted = str(moddict_mapping_reverse(mod_type))

        if mod_type != "":
            os.makedirs(os.path.join(output_folder,f"statistics",mod_type_converted), exist_ok=True)

        if gene_id != "" and mod_type != "":
            output_name = os.path.join(output_folder,f"statistics",mod_type_converted,f"{gene_id}_{mod_type_converted}")
        elif gene_id != "":
            output_name = os.path.join(output_folder,f"statistics",mod_type_converted,f"{gene_id}_{mod_type_converted}")
        elif mod_type != "":
            output_name = os.path.join(output_folder,f"statistics",mod_type_converted,f"all_genes_{mod_type_converted}")
        else:
            output_name = os.path.join(output_folder,f"statistics",f"all_genes_all_modtypes")
        fig.savefig(f"{output_name}_absolute_stacked_barplot_samples.svg", format="svg")
        fig.savefig(f"{output_name}_relative_stacked_barplot_samples.png", format="png")
        fig2.savefig(f"{output_name}_absolute_stacked_barplot_conditions.svg", format="svg")
        fig2.savefig(f"{output_name}_relative_stacked_barplot_conditions.png", format="png")
        fig3.savefig(f"{output_name}_metagene_plot_including_intronic_regions.svg", format="svg")
        fig3.savefig(f"{output_name}_metagene_plot_including_intronic_regions.png", format="png")
        fig4.savefig(f"{output_name}_metagene_plot_exonic_regions.svg", format="svg")
        fig4.savefig(f"{output_name}_metagene_plot_exonic_regions.png", format="png")
        exact_profiles.write_csv(f"{output_name}_metagene_plot_exonic_regions_profiles.tsv", separator="\t")

    return interpolated_transcripts_df, feature_distribution_df, fig, fig2, fig3, fig4

# ---------------------------------------------------------------------------
# Exact metagene on spliced transcript coordinates
# ---------------------------------------------------------------------------
REGIONS = ("5'UTR", "CDS", "3'UTR")


def build_spliced_exon_table(gene_body_df):
    """One row per exon piece (5'UTR / CDS / 3'UTR) of the selected transcript per gene.

    Coordinates are converted to 0-based half-open (GTF is 1-based inclusive) so they can be
    joined directly with modkit/DModE BED positions. For every piece the distance of its 5' end
    from the 5' end of its region along the *spliced* transcript (Region_offset) and the total
    spliced length of the region (Region_length) are added, both in transcript 5'->3' order.
    """
    g = gene_body_df
    if not isinstance(g, pl.DataFrame):
        g = pl.from_pandas(g)
    cols = {c.lower(): c for c in g.columns}
    g = g.select([
        pl.col(cols["seqname"] if "seqname" in cols else cols["chromosome"]).cast(pl.Utf8).alias("Chromosome"),
        (pl.col(cols["start"]) - 1).alias("Start"),
        pl.col(cols["end"]).alias("End"),
        pl.col(cols["feature"]).alias("Region"),
        pl.col(cols["strand"]).cast(pl.Utf8).alias("Strand"),
        pl.col(cols["gene_id"]).alias("Gene_id"),
        pl.col(cols["gene_name"]).alias("Gene_name"),
        pl.col(cols["transcript_id"]).alias("Transcript_id"),
    ]).filter(pl.col("Region").is_in(REGIONS)).unique()
    g = g.with_columns([
        (pl.col("End") - pl.col("Start")).alias("Exon_length"),
        pl.when(pl.col("Strand") == "+").then(pl.col("Start")).otherwise(-pl.col("End")).alias("_order"),
    ]).sort(["Transcript_id", "Region", "_order"])
    g = g.with_columns([
        (pl.col("Exon_length").cum_sum().over(["Transcript_id", "Region"]) - pl.col("Exon_length")).alias("Region_offset"),
        pl.col("Exon_length").sum().over(["Transcript_id", "Region"]).alias("Region_length"),
    ]).drop("_order")
    return g


def map_sites_to_metagene(sites, exon_table):
    """Place sites on the spliced 5'UTR/CDS/3'UTR template.

    sites: DataFrame (pandas or polars) with Chromosome, Start (0-based), Strand and any other columns.
    Returns a polars DataFrame with the site columns plus Gene_id, Gene_name, Transcript_id, Region,
    Rel (0-1 position within the region along the spliced transcript) and Weight (1 / number of
    genes the site maps to, so every site counts once in total).
    The join is strand-specific; a site is only assigned to an exon of a gene on the same strand.
    """
    s = sites.to_pandas() if isinstance(sites, pl.DataFrame) else sites.copy()
    s = s.reset_index(drop=True)
    # site columns that clash with the exon payload would be shadowed in the join -> keep them as *_site
    clash = [c for c in exon_table.columns if c in s.columns and c not in ("Chromosome", "Start", "End", "Strand")]
    s = s.rename(columns={c: f"{c}_site" for c in clash})
    s["_site"] = np.arange(len(s))
    s["Chromosome"] = s["Chromosome"].astype(str)
    s["Strand"] = s["Strand"].astype(str)
    s["End"] = s["Start"] + 1
    joined = pr.PyRanges(s).join(pr.PyRanges(exon_table.to_pandas()), strandedness="same", suffix="_exon").df
    if len(joined) == 0:
        return pl.DataFrame()
    for c in ("Chromosome", "Strand"):
        joined[c] = joined[c].astype(str)
    plus = joined["Strand"] == "+"
    pos = np.where(plus, joined["Start"] - joined["Start_exon"], joined["End_exon"] - 1 - joined["Start"])
    joined["Rel"] = (joined["Region_offset"] + pos + 0.5) / joined["Region_length"]
    joined["Weight"] = 1.0 / joined.groupby("_site")["_site"].transform("size")
    return pl.from_pandas(joined.drop(columns=["End_exon", "Exon_length"]))


def _template_bins(bins):
    """Bin edges on the 0-3 template (5'UTR 0-1, CDS 1-2, 3'UTR 2-3) with bins[i] bins per region."""
    edges = np.concatenate([np.linspace(i, i + 1, b + 1)[:-1] for i, b in enumerate(bins)] + [np.array([3.0])])
    return edges


def metagene_profile(mapped, bins=(20, 20, 20), weight_col="Weight"):
    """Site density on the 0-3 template (5'UTR 0-1, CDS 1-2, 3'UTR 2-3).

    Density is per unit of template length (it integrates to 1 over 0-3), so values are
    comparable between regions and do not depend on how many bins a region gets.
    Returns (density, bin_edges).
    """
    edges = _template_bins(bins)
    if mapped is None or mapped.height == 0:
        return np.zeros(len(edges) - 1), edges
    x = mapped["Region"].replace_strict({r: i for i, r in enumerate(REGIONS)}, return_dtype=pl.Float64).to_numpy() \
        + np.clip(mapped["Rel"].to_numpy(), 0, 1 - 1e-12)
    w = mapped[weight_col].to_numpy() if weight_col in mapped.columns else np.ones(mapped.height)
    h, _ = np.histogram(x, edges, weights=w)
    dens = h / (h.sum() * np.diff(edges)) if h.sum() > 0 else h.astype(float)
    return dens, edges


def _smooth_template(dens, bins, smoothing, smooth_across_regions):
    return smooth_by_region(dens, bins[0], bins[1], bins[2], smoothing, smooth_across_regions)


def _style_template_axes(ax, title=""):
    for v, lab in ((1, "start"), (2, "stop")):
        ax.axvline(v, color="black", linestyle=":", linewidth=1, zorder=1.5)   # above the grey fill, below the curves
        ax.text(v, 1.0, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
    ax.set_xticks([0.5, 1.5, 2.5])
    ax.set_xticklabels(["5′UTR", "CDS", "3′UTR"])
    ax.set_xlim(0, 3)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Site density")
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, pad=18)


def _profile_table(dens, edges, bins, smoothing, smooth_across_regions, group):
    reg = np.repeat(REGIONS, bins)
    return pl.DataFrame({"group": group, "bin": np.arange(len(dens)), "region": reg,
                         "x_start": edges[:-1], "x_end": edges[1:], "x_center": (edges[:-1] + edges[1:]) / 2,
                         "density": dens,
                         "density_smoothed": _smooth_template(dens, bins, smoothing, smooth_across_regions)})


def metagene_exact_condition_plot(mapped, bins=(20, 20, 20), smoothing=1, smooth_across_regions=False, title=""):
    """Exon-only metagene per condition from map_sites_to_metagene output (needs a Condition column).
    Every site x sample row counts once (divided over the genes it maps to)."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    rows = []
    for cond in sorted(mapped["Condition"].unique().to_list()):
        sub = mapped.filter(pl.col("Condition") == cond)
        dens, edges = metagene_profile(sub, bins)
        t = _profile_table(dens, edges, bins, smoothing, smooth_across_regions, cond)
        rows.append(t)
        n_sites = sub.select(["Chromosome", "Start", "Strand"]).n_unique()
        n_samples = sub["Sample"].n_unique() if "Sample" in sub.columns else 1
        ax.plot(t["x_center"], t["density_smoothed"], lw=1.5, label=f"{cond} ({n_sites:,} sites, {n_samples} samples)")
    _style_template_axes(ax, title)
    ymax = max([max(np.nanmax(l.get_ydata()), 0) for l in ax.get_lines() if len(l.get_ydata()) > 3] +
               [max(c.get_paths()[0].vertices[:, 1].max(), 0) for c in ax.collections if c.get_paths()] + [1e-9])
    ax.set_ylim(0, ymax * 1.4)   # headroom so the legend does not cover the curves
    ax.legend(loc="upper left", frameon=False)
    plt.tight_layout()
    return fig, pl.concat(rows)


def _comparison_from_name(diff_table):
    """'infected_VS_uninfected_diff_gene_mod.tsv' -> 'infected' (the condition the difference refers to)."""
    if isinstance(diff_table, str):
        base = os.path.basename(diff_table)
        if "_VS_" in base:
            return base.split("_VS_")[0]
    return ""


def metagene_differential(diff_table, gene_body_df, alpha=0.05, min_freq_diff=10.0, mod_type="",
                          bins=(20, 20, 20), smoothing=1, smooth_across_regions=False,
                          output_folder="", condition_name="", min_sites_curve=20):
    """Metagene of differential modification sites from a DModE *_diff_gene_mod.tsv table.

    Groups: gained (padj < alpha and diff >= +min_freq_diff), lost (padj < alpha and diff <=
    -min_freq_diff) and all tested sites of the same modification type (grey background).
    Returns the figure, the profiles (density per template length, raw and smoothed) and a
    per-region table (sites per region and sites per 1,000 tested sites).
    """
    condition_name = condition_name or _comparison_from_name(diff_table)
    d = pd.read_csv(diff_table, sep="\t") if isinstance(diff_table, str) else diff_table.copy()
    d = d.drop_duplicates("positions") if "positions" in d.columns else d
    if mod_type != "":
        d = d[d["mod_type"] == str(moddict_mapping_reverse(mod_type))]
    d = d.rename(columns={"chrom": "Chromosome", "start": "Start", "strand": "Strand"})
    d = d[["Chromosome", "Start", "Strand", "mod_type", "mod_freq_diff", "padj"] + (["positions"] if "positions" in d.columns else [])]
    sig = d["padj"] < alpha
    d["Group"] = np.where(sig & (d["mod_freq_diff"] >= min_freq_diff), "gained",
                          np.where(sig & (d["mod_freq_diff"] <= -min_freq_diff), "lost", "not significant"))
    exon_table = build_spliced_exon_table(gene_body_df)
    mapped = map_sites_to_metagene(d, exon_table)
    if mapped.height == 0:
        logger.warning("No differential sites map to the selected transcripts")
        return None, None, None
    suffix = f" in {condition_name}" if condition_name else ""
    groups = {"all tested": mapped, "gained": mapped.filter(pl.col("Group") == "gained"),
              "lost": mapped.filter(pl.col("Group") == "lost")}
    labels = {"all tested": "all tested", "gained": f"gain{suffix}", "lost": f"loss{suffix}"}
    colors = {"gained": "#C9576B", "lost": "#4A6A8C"}
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    profiles, region_rows = [], []
    n_tested_region = mapped.group_by("Region").agg(pl.col("Weight").sum().alias("n"))
    tested = dict(zip(n_tested_region["Region"].to_list(), n_tested_region["n"].to_list()))
    for gname, sub in groups.items():
        dens, edges = metagene_profile(sub, bins)
        t = _profile_table(dens, edges, bins, smoothing, smooth_across_regions, gname)
        profiles.append(t)
        n = int(round(sub["Weight"].sum())) if sub.height else 0
        if n:
            lab = f"{labels[gname]} (n = {n:,})"
            if gname == "all tested":
                ax.fill_between(t["x_center"], t["density_smoothed"], color="#BDBDBD", lw=0, label=lab)
            elif n >= min_sites_curve:
                ax.plot(t["x_center"], t["density_smoothed"], color=colors[gname], lw=1.5, label=lab)
            else:
                # too few sites for a density curve: show the individual positions as ticks
                xs = sub["Region"].replace_strict({r: i for i, r in enumerate(REGIONS)}, return_dtype=pl.Float64).to_numpy() + sub["Rel"].to_numpy()
                ax.plot(xs, np.zeros_like(xs), "|", color=colors[gname], ms=14, mew=1.5,
                        label=f"{lab}, too few sites for a density curve", clip_on=False)
        for r in REGIONS:
            k = float(sub.filter(pl.col("Region") == r)["Weight"].sum()) if sub.height else 0.0
            region_rows.append({"group": gname, "region": r, "sites": round(k, 2),
                                "fraction_of_group": k / n if n else np.nan,
                                "per_1000_tested": 1000 * k / tested.get(r, np.nan)})
    mod_name = d["mod_type"].iloc[0] if mod_type else "all modifications"
    _style_template_axes(ax, f"{mod_name} sites (padj < {alpha:g}, |Δ| ≥ {min_freq_diff:g} pp)")
    ymax = max([max(np.nanmax(l.get_ydata()), 0) for l in ax.get_lines() if len(l.get_ydata()) > 3] +
               [max(c.get_paths()[0].vertices[:, 1].max(), 0) for c in ax.collections if c.get_paths()] + [1e-9])
    ax.set_ylim(0, ymax * 1.4)   # headroom so the legend does not cover the curves
    ax.legend(loc="upper left", frameon=False)
    plt.tight_layout()
    profiles, regions = pl.concat(profiles), pl.DataFrame(region_rows)
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
        tag = str(moddict_mapping_reverse(mod_type)) if mod_type else "all_modtypes"
        base = os.path.join(output_folder, f"differential_metagene_{tag}")
        fig.savefig(f"{base}.svg", format="svg"); fig.savefig(f"{base}.png", format="png", dpi=300)
        profiles.write_csv(f"{base}_profiles.tsv", separator="\t")
        regions.write_csv(f"{base}_regions.tsv", separator="\t")
        mapped.drop(["_site"]).with_columns(
            (pl.col("Region").replace_strict({r: i for i, r in enumerate(REGIONS)}, return_dtype=pl.Float64)
             + pl.col("Rel")).alias("x")).write_csv(f"{base}_sites.tsv", separator="\t")
    return fig, profiles, regions
