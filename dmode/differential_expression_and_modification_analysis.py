import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
import os
import warnings
from scipy.stats import linregress

def gene_expression_vs_modification_differcence_scatterplot(
        data_dict: dict,
        output_dir: str,
        log2fc_threshold: float = 0,
        operational_level: str = 'genome'
):  
    """
    Plots a scatterplot comparing gene expression and modification differences.
    Analysis needed to be done before running this function: 
    1.diff_genome_modification_condition_comparison
    2.diff_gene_expression_analysis
    The output_dir should be the directory where both analysis results are stored.
    """    

    # Load data
    modification_df = data_dict.get('modification')
    expression_df = data_dict.get('expression')
    annotation_file = data_dict.get('annotation')

    # Determine the modification type to filter on based on available types in the modification dataframe
    available_mod_types = modification_df['mod_type'].unique()
    
    # All plots will be saved in a new directory in the outputdir
    output_dir = os.path.join(output_dir, 'expression_and_modification_analysis')
    os.makedirs(output_dir, exist_ok=True)

    # Iterate over available modification types and create separate plots for each
    for modtype in available_mod_types:
        # Filter modification dataframe for specific modification type
        modification_df_filtered = modification_df[modification_df['mod_type'] == modtype].copy()

        if operational_level == 'genome':
            # Create position token for annotation and modification DataFrames
            annotation_file['positions'] = (
                annotation_file['chrom'].astype(str) + ":" +
                annotation_file['start'].astype(str) + ":" +
                annotation_file['end'].astype(str) + ":" +
                annotation_file['strand'].astype(str) + ":" +
                annotation_file['mod_type'].astype(str)
            )

            # Associate gene_names for modification positions based on annotation file
            modification_df_filtered = modification_df_filtered.merge(
                annotation_file[['positions', 'gene_name']],
                on='positions',
                how='left'
            )

                # Drop rows in modification_df where gene_name is NA
            modification_df_filtered = modification_df_filtered.dropna(subset=['gene_name'])
            
            if len(modification_df_filtered) == 0:
                print(f"WARNING: No modification data left for {modtype} after merging with annotations")
                continue

            # Merge modification and expression data only on gene_name
            merged_df = pd.merge(
                modification_df_filtered,
                expression_df[['gene_name', 'log2FoldChange', 'padj']],
                on='gene_name',
                how='left',
                suffixes=('_mod', '_exp')
            ) 

            # Add significance column: True if both padj_x and padj_y < 0.05
            merged_df['all significance'] = (merged_df['padj_mod'] < 0.05) & (merged_df['padj_exp'] < 0.05)
            merged_df['mod significance'] = (merged_df['padj_mod'] < 0.05)
            merged_df['exp significance'] = (merged_df['padj_exp'] < 0.05) 

            # Initialize Scatterplot, x= mod_freq_diff, y= log2FoldChange
            plt.figure(figsize=(10, 8))
            # Plot non-significant points in a stronger gray: non significant in modification testing AND non significant in gene expression 
            sub_nonsig = merged_df[~merged_df['mod significance'] & ~merged_df['exp significance']]
            if not sub_nonsig.empty:
                plt.scatter(
                    sub_nonsig['mod_freq_diff'],
                    sub_nonsig['log2FoldChange'],
                    c='#888888',  # Stronger gray
                    alpha=0.15,
                    label=f'(nonsig)',
                    edgecolors='none',
                    zorder=1
                )

            #Plot points which are only significant in gene expression, but not significant in differential modification testing
            sub_exp_sig = merged_df[~merged_df['mod significance'] & merged_df['exp significance']]
            if not sub_exp_sig.empty:
                scatter = plt.scatter(
                    sub_exp_sig['mod_freq_diff'],
                    sub_exp_sig['log2FoldChange'],
                    c="#E20C3A",
                    alpha=0.15,
                    label=f'(exp sig)',
                    edgecolors='none',
                    zorder=2
                )

            # Plot points which are only significant in differential modification testing, but not significant in gene expression
            sub_mod_sig = merged_df[merged_df['mod significance'] & ~merged_df['exp significance']]
            if not sub_mod_sig.empty:
                scatter = plt.scatter(
                    sub_mod_sig['mod_freq_diff'],
                    sub_mod_sig['log2FoldChange'],
                    c="#3A0CE2",
                    alpha=0.15,
                    label=f'(mod sig)',
                    edgecolors='none',
                    zorder=2
                )
            
            # Plot all significant points with black (both in gene exp and mod freq signficant)
            sub_sig = merged_df[merged_df['all significance']]
            if not sub_sig.empty:
                scatter = plt.scatter(
                    sub_sig['mod_freq_diff'],
                    sub_sig['log2FoldChange'],
                    c="#000000",
                    alpha=0.15,
                    label=f'(all sig)',
                    edgecolors='none',
                    zorder=2
                )

            plt.axhline(0, color='grey', linestyle='--')
            plt.axvline(0, color='grey', linestyle='--')
            plt.title(f'Gene Expression vs. {modtype} Frequency Difference')
            plt.xlabel(f'{modtype} Frequency Difference')
            plt.ylabel('Log2 Fold Change in Gene Expression')
            # Legend: significance categories (color codes)
            significance_legend_elements = [
                mlines.Line2D([], [], color='#888888', marker='o', linestyle='None', markersize=10, label='Non-significant'),
                mlines.Line2D([], [], color='#3A0CE2', marker='o', linestyle='None', markersize=10, label='Mod significant only'),
                mlines.Line2D([], [], color='#E20C3A', marker='o', linestyle='None', markersize=10, label='Exp significant only'),
                mlines.Line2D([], [], color='#000000', marker='o', linestyle='None', markersize=10, label='Significant in both'),
            ]
            # Annotate top genes from each quadrant in the combined plot
            merged_df_copy = merged_df.copy()
            # Normalize coordinates to account for different scales
            x_normalized = (merged_df_copy['mod_freq_diff'] - merged_df_copy['mod_freq_diff'].mean()) / merged_df_copy['mod_freq_diff'].std()
            y_normalized = (merged_df_copy['log2FoldChange'] - merged_df_copy['log2FoldChange'].mean()) / merged_df_copy['log2FoldChange'].std()
            merged_df_copy['distance_from_origin'] = np.sqrt(x_normalized**2 + y_normalized**2)
            
            # Define quadrants and get top 5 genes from each
            quadrants_combined = [
                merged_df_copy[(merged_df_copy['mod_freq_diff'] > 0) & (merged_df_copy['log2FoldChange'] > 0)],  # Q1: both positive
                merged_df_copy[(merged_df_copy['mod_freq_diff'] < 0) & (merged_df_copy['log2FoldChange'] > 0)],  # Q2: mod negative, exp positive
                merged_df_copy[(merged_df_copy['mod_freq_diff'] < 0) & (merged_df_copy['log2FoldChange'] < 0)],  # Q3: both negative
                merged_df_copy[(merged_df_copy['mod_freq_diff'] > 0) & (merged_df_copy['log2FoldChange'] < 0)]   # Q4: mod positive, exp negative
            ]
            
            # Annotate top 15 genes from each quadrant
            for quad_df in quadrants_combined:
                if not quad_df.empty:
                    top_genes_in_quad = quad_df.nlargest(15, 'distance_from_origin')
                    for _, point in top_genes_in_quad.iterrows():
                        plt.annotate(
                            point['gene_name'],
                            (point['mod_freq_diff'], point['log2FoldChange']),
                            xytext=(5, 5),  # offset in points
                            textcoords='offset points',
                            fontsize=7,
                            alpha=0.9,
                            arrowprops=dict(arrowstyle='-', color='gray', alpha=0.6, lw=0.5)
                        )
            
            legend = plt.legend(handles=significance_legend_elements, title='Significances', loc='upper right')
            legend.get_frame().set_facecolor('none')
            legend.get_frame().set_edgecolor('none')
            plt.tight_layout()
            
            # Store the axis limits from the combined plot for consistent scaling
            x_limits = plt.xlim()
            y_limits = plt.ylim()
            
            #Save the plot in a directory named after the modification type, create new directory if it does not exist
            mod_output_dir = os.path.join(output_dir, modtype)
            os.makedirs(mod_output_dir, exist_ok=True)
            plt.savefig(os.path.join(mod_output_dir, f'gene_expression_vs_{modtype}_difference_scatterplot_combined.png'))
            plt.close()
            
            # Save the merged dataframe as CSV for HTML report
            merged_df.to_csv(os.path.join(mod_output_dir, f'gene_expression_vs_{modtype}_difference_data.csv'), index=False)

            # Create individual plots for each significance category
            categories = [
                ('nonsig', sub_nonsig, '#888888', 'Non-significant'),
                ('exp_sig', sub_exp_sig, '#E20C3A', 'Expression significant only'),
                ('mod_sig', sub_mod_sig, '#3A0CE2', 'Modification significant only'),
                ('all_sig', sub_sig, '#000000', 'Significant in both')
            ]
            
            for cat_name, cat_data, color, title in categories:
                if not cat_data.empty:
                    plt.figure(figsize=(10, 8))
                    plt.scatter(
                        cat_data['mod_freq_diff'],
                        cat_data['log2FoldChange'],
                        c=color,
                        alpha=0.6,
                        edgecolors='none',
                        zorder=2
                    )
                    
                    # Calculate distance from origin and annotate top genes from each quadrant
                    cat_data_copy = cat_data.copy()
                    # Normalize coordinates to account for different scales
                    x_normalized = (cat_data_copy['mod_freq_diff'] - cat_data_copy['mod_freq_diff'].mean()) / cat_data_copy['mod_freq_diff'].std()
                    y_normalized = (cat_data_copy['log2FoldChange'] - cat_data_copy['log2FoldChange'].mean()) / cat_data_copy['log2FoldChange'].std()
                    cat_data_copy['distance_from_origin'] = np.sqrt(x_normalized**2 + y_normalized**2)
                    
                    # Define quadrants and get top 5 genes from each
                    quadrants_cat = [
                        cat_data_copy[(cat_data_copy['mod_freq_diff'] > 0) & (cat_data_copy['log2FoldChange'] > 0)],  # Q1: both positive
                        cat_data_copy[(cat_data_copy['mod_freq_diff'] < 0) & (cat_data_copy['log2FoldChange'] > 0)],  # Q2: mod negative, exp positive
                        cat_data_copy[(cat_data_copy['mod_freq_diff'] < 0) & (cat_data_copy['log2FoldChange'] < 0)],  # Q3: both negative
                        cat_data_copy[(cat_data_copy['mod_freq_diff'] > 0) & (cat_data_copy['log2FoldChange'] < 0)]   # Q4: mod positive, exp negative
                    ]
                    
                    # Annotate top 15 genes from each quadrant
                    for quad_df in quadrants_cat:
                        if not quad_df.empty:
                            top_genes_in_quad = quad_df.nlargest(15, 'distance_from_origin')
                            for _, point in top_genes_in_quad.iterrows():
                                plt.annotate(
                                    point['gene_name'],
                                    (point['mod_freq_diff'], point['log2FoldChange']),
                                    xytext=(5, 5),  # offset in points
                                    textcoords='offset points',
                                    fontsize=7,
                                    alpha=0.9,
                                    arrowprops=dict(arrowstyle='-', color='gray', alpha=0.6, lw=0.5)
                                )
                    
                    plt.axhline(0, color='grey', linestyle='--')
                    plt.axvline(0, color='grey', linestyle='--')
                    plt.title(f'Gene Expression vs. {modtype} Frequency Difference - {title}')
                    plt.xlabel(f'{modtype} Frequency Difference')
                    plt.ylabel('Log2 Fold Change in Gene Expression')
                    
                    # Use the same axis limits as the combined plot
                    plt.xlim(x_limits)
                    plt.ylim(y_limits)
                    
                    plt.tight_layout()
                    # Save the plot in a directory named after the modification type, create new directory if it does not exist
                    mod_output_dir = os.path.join(output_dir, modtype)
                    os.makedirs(mod_output_dir, exist_ok=True)
                    plt.savefig(os.path.join(mod_output_dir, f'gene_expression_vs_{modtype}_difference_scatterplot_{cat_name}.png'))
                    plt.close()

        if operational_level == 'transcriptome':
            # Create position token for annotation and modification DataFrames
            annotation_file['positions'] = (
                annotation_file['transcript_id'].astype(str) + ":" +
                annotation_file['start'].astype(str) + ":" +
                annotation_file['end'].astype(str) + ":" +
                annotation_file['strand'].astype(str) + ":" +
                annotation_file['mod_type'].astype(str)
            )

            # Reformat modification_df_filter column 'positions', concatenate strings from columns: id + ":" + start + ":" + end + ":" + strand + ":" + mod_type, id column only take the string until first "|"
            modification_df_filtered['positions'] = (
                modification_df_filtered['id'].str.split('|').str[0] + ":" +
                modification_df_filtered['start'].astype(str) + ":" +
                modification_df_filtered['end'].astype(str) + ":" +
                modification_df_filtered['strand'].astype(str) + ":" +
                modification_df_filtered['mod_type'].astype(str)
            )

            # Associate gene_names for modification positions based on annotation file
            modification_df_filtered = modification_df_filtered.merge(
                annotation_file[['positions', 'transcript_name']],
                on='positions',
                how='left'
            )


                # Drop rows in modification_df where gene_name is NA
            modification_df_filtered = modification_df_filtered.dropna(subset=['transcript_name'])
            
            if len(modification_df_filtered) == 0:
                print(f"WARNING: No modification data left for {modtype} after merging with annotations")
                continue

            # Merge modification and expression data only on gene_name
            merged_df = pd.merge(
                modification_df_filtered,
                expression_df[['transcript_name', 'log2FoldChange', 'padj']],
                on='transcript_name',
                how='left',
                suffixes=('_mod', '_exp')
            ) 

            # Add significance column: True if both padj_x and padj_y < 0.05
            merged_df['all significance'] = (merged_df['padj_mod'] < 0.05) & (merged_df['padj_exp'] < 0.05)
            merged_df['mod significance'] = (merged_df['padj_mod'] < 0.05)
            merged_df['exp significance'] = (merged_df['padj_exp'] < 0.05) 

            # Initialize Scatterplot, x= mod_freq_diff, y= log2FoldChange
            plt.figure(figsize=(10, 8))
            # Plot non-significant points in a stronger gray: non significant in modification testing AND non significant in gene expression 
            sub_nonsig = merged_df[~merged_df['mod significance'] & ~merged_df['exp significance']]
            if not sub_nonsig.empty:
                plt.scatter(
                    sub_nonsig['mod_freq_diff'],
                    sub_nonsig['log2FoldChange'],
                    c='#888888',  # Stronger gray
                    alpha=0.15,
                    label=f'(nonsig)',
                    edgecolors='none',
                    zorder=1
                )

            #Plot points which are only significant in gene expression, but not significant in differential modification testing
            sub_exp_sig = merged_df[~merged_df['mod significance'] & merged_df['exp significance']]
            if not sub_exp_sig.empty:
                scatter = plt.scatter(
                    sub_exp_sig['mod_freq_diff'],
                    sub_exp_sig['log2FoldChange'],
                    c="#E20C3A",
                    alpha=0.15,
                    label=f'(exp sig)',
                    edgecolors='none',
                    zorder=2
                )

            # Plot points which are only significant in differential modification testing, but not significant in gene expression
            sub_mod_sig = merged_df[merged_df['mod significance'] & ~merged_df['exp significance']]
            if not sub_mod_sig.empty:
                scatter = plt.scatter(
                    sub_mod_sig['mod_freq_diff'],
                    sub_mod_sig['log2FoldChange'],
                    c="#3A0CE2",
                    alpha=0.15,
                    label=f'(mod sig)',
                    edgecolors='none',
                    zorder=2
                )
            
            # Plot all significant points with black (both in gene exp and mod freq signficant)
            sub_sig = merged_df[merged_df['all significance']]
            if not sub_sig.empty:
                scatter = plt.scatter(
                    sub_sig['mod_freq_diff'],
                    sub_sig['log2FoldChange'],
                    c="#000000",
                    alpha=0.15,
                    label=f'(all sig)',
                    edgecolors='none',
                    zorder=2
                )

            plt.axhline(0, color='grey', linestyle='--')
            plt.axvline(0, color='grey', linestyle='--')
            plt.title(f'Transcript Expression vs. {modtype} Frequency Difference')
            plt.xlabel(f'{modtype} Frequency Difference')
            plt.ylabel('Log2 Fold Change in Transcript Expression')
            # Legend: significance categories (color codes)
            significance_legend_elements = [
                mlines.Line2D([], [], color='#888888', marker='o', linestyle='None', markersize=10, label='Non-significant'),
                mlines.Line2D([], [], color='#3A0CE2', marker='o', linestyle='None', markersize=10, label='Mod significant only'),
                mlines.Line2D([], [], color='#E20C3A', marker='o', linestyle='None', markersize=10, label='Exp significant only'),
                mlines.Line2D([], [], color='#000000', marker='o', linestyle='None', markersize=10, label='Significant in both'),
            ]
            # Annotate top genes from each quadrant in the combined plot
            merged_df_copy = merged_df.copy()
            # Normalize coordinates to account for different scales
            x_normalized = (merged_df_copy['mod_freq_diff'] - merged_df_copy['mod_freq_diff'].mean()) / merged_df_copy['mod_freq_diff'].std()
            y_normalized = (merged_df_copy['log2FoldChange'] - merged_df_copy['log2FoldChange'].mean()) / merged_df_copy['log2FoldChange'].std()
            merged_df_copy['distance_from_origin'] = np.sqrt(x_normalized**2 + y_normalized**2)
            
            # Define quadrants and get top 5 genes from each
            quadrants_combined = [
                merged_df_copy[(merged_df_copy['mod_freq_diff'] > 0) & (merged_df_copy['log2FoldChange'] > 0)],  # Q1: both positive
                merged_df_copy[(merged_df_copy['mod_freq_diff'] < 0) & (merged_df_copy['log2FoldChange'] > 0)],  # Q2: mod negative, exp positive
                merged_df_copy[(merged_df_copy['mod_freq_diff'] < 0) & (merged_df_copy['log2FoldChange'] < 0)],  # Q3: both negative
                merged_df_copy[(merged_df_copy['mod_freq_diff'] > 0) & (merged_df_copy['log2FoldChange'] < 0)]   # Q4: mod positive, exp negative
            ]
            
            # Annotate top 15 genes from each quadrant
            for quad_df in quadrants_combined:
                if not quad_df.empty:
                    top_genes_in_quad = quad_df.nlargest(15, 'distance_from_origin')
                    for _, point in top_genes_in_quad.iterrows():
                        plt.annotate(
                            point['transcript_name'],
                            (point['mod_freq_diff'], point['log2FoldChange']),
                            xytext=(5, 5),  # offset in points
                            textcoords='offset points',
                            fontsize=7,
                            alpha=0.9,
                            arrowprops=dict(arrowstyle='-', color='gray', alpha=0.6, lw=0.5)
                        )
            
            legend = plt.legend(handles=significance_legend_elements, title='Significances', loc='upper right')
            legend.get_frame().set_facecolor('none')
            legend.get_frame().set_edgecolor('none')
            plt.tight_layout()
            
            # Store the axis limits from the combined plot for consistent scaling
            x_limits = plt.xlim()
            y_limits = plt.ylim()
            
            #Save the plot in a directory named after the modification type, create new directory if it does not exist
            mod_output_dir = os.path.join(output_dir, modtype)
            os.makedirs(mod_output_dir, exist_ok=True)
            plt.savefig(os.path.join(mod_output_dir, f'transcript_expression_vs_{modtype}_difference_scatterplot_combined.png'))
            plt.close()
            
            # Save the merged dataframe as CSV for HTML report
            merged_df.to_csv(os.path.join(mod_output_dir, f'transcript_expression_vs_{modtype}_difference_data.csv'), index=False)

            # Create individual plots for each significance category
            categories = [
                ('nonsig', sub_nonsig, '#888888', 'Non-significant'),
                ('exp_sig', sub_exp_sig, '#E20C3A', 'Expression significant only'),
                ('mod_sig', sub_mod_sig, '#3A0CE2', 'Modification significant only'),
                ('all_sig', sub_sig, '#000000', 'Significant in both')
            ]
            
            for cat_name, cat_data, color, title in categories:
                if not cat_data.empty:
                    plt.figure(figsize=(10, 8))
                    plt.scatter(
                        cat_data['mod_freq_diff'],
                        cat_data['log2FoldChange'],
                        c=color,
                        alpha=0.6,
                        edgecolors='none',
                        zorder=2
                    )
                    
                    # Calculate distance from origin and annotate top genes from each quadrant
                    cat_data_copy = cat_data.copy()
                    # Normalize coordinates to account for different scales
                    x_normalized = (cat_data_copy['mod_freq_diff'] - cat_data_copy['mod_freq_diff'].mean()) / cat_data_copy['mod_freq_diff'].std()
                    y_normalized = (cat_data_copy['log2FoldChange'] - cat_data_copy['log2FoldChange'].mean()) / cat_data_copy['log2FoldChange'].std()
                    cat_data_copy['distance_from_origin'] = np.sqrt(x_normalized**2 + y_normalized**2)
                    
                    # Define quadrants and get top 5 genes from each
                    quadrants_cat = [
                        cat_data_copy[(cat_data_copy['mod_freq_diff'] > 0) & (cat_data_copy['log2FoldChange'] > 0)],  # Q1: both positive
                        cat_data_copy[(cat_data_copy['mod_freq_diff'] < 0) & (cat_data_copy['log2FoldChange'] > 0)],  # Q2: mod negative, exp positive
                        cat_data_copy[(cat_data_copy['mod_freq_diff'] < 0) & (cat_data_copy['log2FoldChange'] < 0)],  # Q3: both negative
                        cat_data_copy[(cat_data_copy['mod_freq_diff'] > 0) & (cat_data_copy['log2FoldChange'] < 0)]   # Q4: mod positive, exp negative
                    ]
                    
                    # Annotate top 15 genes from each quadrant
                    for quad_df in quadrants_cat:
                        if not quad_df.empty:
                            top_genes_in_quad = quad_df.nlargest(15, 'distance_from_origin')
                            for _, point in top_genes_in_quad.iterrows():
                                plt.annotate(
                                    point['transcript_name'],
                                    (point['mod_freq_diff'], point['log2FoldChange']),
                                    xytext=(5, 5),  # offset in points
                                    textcoords='offset points',
                                    fontsize=7,
                                    alpha=0.9,
                                    arrowprops=dict(arrowstyle='-', color='gray', alpha=0.6, lw=0.5)
                                )
                    
                    plt.axhline(0, color='grey', linestyle='--')
                    plt.axvline(0, color='grey', linestyle='--')
                    plt.title(f'Transcript Expression vs. {modtype} Frequency Difference - {title}')
                    plt.xlabel(f'{modtype} Frequency Difference')
                    plt.ylabel('Log2 Fold Change in Transcript Expression')

                    # Use the same axis limits as the combined plot
                    plt.xlim(x_limits)
                    plt.ylim(y_limits)
                    
                    plt.tight_layout()
                    # Save the plot in a directory named after the modification type, create new directory if it does not exist
                    mod_output_dir = os.path.join(output_dir, modtype)
                    os.makedirs(mod_output_dir, exist_ok=True)
                    plt.savefig(os.path.join(mod_output_dir, f'transcript_expression_vs_{modtype}_difference_scatterplot_{cat_name}.png'))
                    plt.close()
            
            


def expression_modification_correlation_scatterplot(
        data_dict: dict,
        output_dir: str,
        log2fc_threshold: float = 0,
        operational_level: str = 'genome'
):

    """
    Plots a scatterplot comparing expression and modification differences per quadrant,
    only for significant genes/transcripts and modifications (padj < 0.05).
    
    Quadrants:
    1. Mod Down, Expression Up (negative correlation)
    2. Both Up (positive correlation)
    3. Both Down (positive correlation)
    4. Expression Down, Mod Up (negative correlation)

    Parameters
    ----------
    data_dict : dict
        Dictionary containing 'modification', 'expression', and 'annotation' DataFrames
    output_dir : str
        Directory to save output plots
    log2fc_threshold : float
        Log2 fold change threshold (default: 0)
    operational_level : str
        Either 'genome' for gene-level or 'transcriptome' for transcript-level analysis
    """
    # Load data
    modification_df = data_dict.get('modification')
    expression_df = data_dict.get('expression')
    annotation_file = data_dict.get('annotation')   

    # Determine entity name column based on operational level
    entity_name_col = 'transcript_name' if operational_level == 'transcriptome' else 'gene_name'
    entity_label = 'Transcript' if operational_level == 'transcriptome' else 'Gene'
    
    # Determine the modification type to filter on based on available types in the modification dataframe
    available_mod_types = modification_df['mod_type'].unique()
    
    # All plots will be saved in a new directory in the outputdir
    output_dir = os.path.join(output_dir, 'expression_and_modification_analysis')
    os.makedirs(output_dir, exist_ok=True)

    # Iterate over available modification types and create separate plots for each
    for modtype in available_mod_types:
        # Filter modification dataframe for specific modification type
        modification_df_filtered = modification_df[modification_df['mod_type'] == modtype].copy()

        # Create position tokens based on operational level
        if operational_level == 'genome':
            # Genome level: use chromosome coordinates
            annotation_file['positions'] = (
                annotation_file['chrom'].astype(str) + ":" +
                annotation_file['start'].astype(str) + ":" +    
                annotation_file['end'].astype(str) + ":" +
                annotation_file['strand'].astype(str) + ":" +
                annotation_file['mod_type'].astype(str)
            )
        else:  # transcriptome
            # Transcript level: use transcript_id coordinates
            annotation_file['positions'] = (
                annotation_file['transcript_id'].astype(str) + ":" +
                annotation_file['start'].astype(str) + ":" +
                annotation_file['end'].astype(str) + ":" +
                annotation_file['strand'].astype(str) + ":" +
                annotation_file['mod_type'].astype(str)
            )
            
            # Reformat modification positions to match annotation format
            modification_df_filtered['positions'] = (
                modification_df_filtered['id'].str.split('|').str[0] + ":" +
                modification_df_filtered['start'].astype(str) + ":" +
                modification_df_filtered['end'].astype(str) + ":" +
                modification_df_filtered['strand'].astype(str) + ":" +
                modification_df_filtered['mod_type'].astype(str)
            )
        
        # Associate entity names (gene_name or transcript_name) for modification positions
        modification_df_filtered = modification_df_filtered.merge(
            annotation_file[['positions', entity_name_col]],
            on='positions',
            how='left'
        )
        
        # Drop rows where entity_name is NA
        modification_df_filtered = modification_df_filtered.dropna(subset=[entity_name_col])
        
        # Merge modification and expression data on entity_name
        merged_df = pd.merge(
            modification_df_filtered,
            expression_df[[entity_name_col, 'log2FoldChange', 'padj']],
            on=entity_name_col,
            how='left',
            suffixes=('_mod', '_exp')
        )
        
        # Add significance column: True if both padj_mod and padj_exp < 0.05
        merged_df['all significance'] = (merged_df['padj_mod'] < 0.05) & (merged_df['padj_exp'] < 0.05) 
        
        # Only keep rows where both expression and modification are significant
        sig_df = merged_df[merged_df['all significance']].copy()
        
        # Drop rows with missing values in required columns
        sig_df = sig_df.dropna(subset=['log2FoldChange', 'mod_freq_diff'])
        
        # Define quadrants (using entity_label for titles)
        quadrants = [
            {'name': f'Q1_mod_down_{entity_label.lower()}_up', 
             'cond': (sig_df['log2FoldChange'] > 0) & (sig_df['mod_freq_diff'] < 0), 
             'title': f'Q1: Mod Down, {entity_label} Up'},
            {'name': 'Q2_both_up', 
             'cond': (sig_df['log2FoldChange'] > 0) & (sig_df['mod_freq_diff'] > 0), 
             'title': 'Q2: Both Up'},
            {'name': 'Q3_both_down', 
             'cond': (sig_df['log2FoldChange'] < 0) & (sig_df['mod_freq_diff'] < 0), 
             'title': 'Q3: Both Down'},
            {'name': f'Q4_{entity_label.lower()}_down_mod_up', 
             'cond': (sig_df['log2FoldChange'] < 0) & (sig_df['mod_freq_diff'] > 0), 
             'title': f'Q4: {entity_label} Down, Mod Up'},
        ]

        # Scientific color palette for quadrants (colorblind-friendly)
        colors = ['#0072B2', '#009E73', '#E69F00', '#D55E00']  # Blue, Green, Orange, Red
        
        plt.figure(figsize=(12, 10))
        
        # Plot all points, colored by quadrant, and perform regression analysis
        for idx, quad in enumerate(quadrants):
            quad_df = sig_df[quad['cond']]
            if not quad_df.empty:
                # Scatter plot for this quadrant
                plt.scatter(
                    quad_df['mod_freq_diff'],
                    quad_df['log2FoldChange'],
                    c=colors[idx],
                    alpha=1.0,
                    label=f'{modtype} ({quad["title"]})',
                    edgecolors='none',
                    zorder=2
                ) 
                
                # Regression analysis for this quadrant (with error handling)
                x = quad_df['mod_freq_diff']
                y = quad_df['log2FoldChange']
                
                # Check if we have enough data points and sufficient variance for regression
                if len(x) >= 3 and x.std() > 0 and y.std() > 0:
                    try:
                        # Suppress runtime warnings from linregress (handles edge cases internally)
                        with warnings.catch_warnings():
                            warnings.filterwarnings('ignore', category=RuntimeWarning)
                            slope, intercept, r_value, p_value, std_err = linregress(x, y)
                        
                        # Only plot regression line if results are valid
                        if np.isfinite(slope) and np.isfinite(intercept) and np.isfinite(r_value):
                            x_vals = np.array([x.min(), x.max()])
                            y_vals = intercept + slope * x_vals
                            plt.plot(x_vals, y_vals, color='black', linestyle='-', linewidth=2, 
                                    label=f'Regression ({quad["title"]})', zorder=3)
                            
                            # Format p-value string
                            p_str = f"{p_value:.5f}" if p_value < 0.01 else f"{p_value:.2f}"
                            
                            # Place annotation for each quadrant in the corners
                            corners = [(0.01, 0.99), (0.99, 0.99), (0.01, 0.01), (0.99, 0.01)]
                            plt.text(corners[idx][0], corners[idx][1],
                                    f"{quad['title']}\nr = {r_value:.2f}\np = {p_str}",
                                    transform=plt.gca().transAxes,
                                    verticalalignment='top' if corners[idx][1] > 0.5 else 'bottom',
                                    horizontalalignment='left' if corners[idx][0] < 0.5 else 'right')
                        else:
                            # If regression results are invalid, just show the quadrant title
                            corners = [(0.01, 0.99), (0.99, 0.99), (0.01, 0.01), (0.99, 0.01)]
                            plt.text(corners[idx][0], corners[idx][1],
                                    f"{quad['title']}\n(insufficient variance)",
                                    transform=plt.gca().transAxes,
                                    verticalalignment='top' if corners[idx][1] > 0.5 else 'bottom',
                                    horizontalalignment='left' if corners[idx][0] < 0.5 else 'right')
                    except Exception as e:
                        # Handle any unexpected errors gracefully
                        print(f"Warning: Could not compute regression for {quad['title']}: {e}")
                        corners = [(0.01, 0.99), (0.99, 0.99), (0.01, 0.01), (0.99, 0.01)]
                        plt.text(corners[idx][0], corners[idx][1],
                                f"{quad['title']}\n(regression failed)",
                                transform=plt.gca().transAxes,
                                verticalalignment='top' if corners[idx][1] > 0.5 else 'bottom',
                                horizontalalignment='left' if corners[idx][0] < 0.5 else 'right')
                else:
                    # Not enough data or variance for regression
                    corners = [(0.01, 0.99), (0.99, 0.99), (0.01, 0.01), (0.99, 0.01)]
                    plt.text(corners[idx][0], corners[idx][1],
                            f"{quad['title']}\n(n={len(x)})",
                            transform=plt.gca().transAxes,
                            verticalalignment='top' if corners[idx][1] > 0.5 else 'bottom',
                            horizontalalignment='left' if corners[idx][0] < 0.5 else 'right')
        
        # Annotate top entities from each quadrant in the correlation plot
        sig_df_copy = sig_df.copy()
        
        # Normalize coordinates to account for different scales
        x_normalized = (sig_df_copy['mod_freq_diff'] - sig_df_copy['mod_freq_diff'].mean()) / sig_df_copy['mod_freq_diff'].std()
        y_normalized = (sig_df_copy['log2FoldChange'] - sig_df_copy['log2FoldChange'].mean()) / sig_df_copy['log2FoldChange'].std()
        sig_df_copy['distance_from_origin'] = np.sqrt(x_normalized**2 + y_normalized**2)
        
        # Define quadrants for annotation and get top 15 entities from each
        quadrants_for_annotation = [
            sig_df_copy[(sig_df_copy['mod_freq_diff'] > 0) & (sig_df_copy['log2FoldChange'] > 0)],  # Q2: both positive
            sig_df_copy[(sig_df_copy['mod_freq_diff'] < 0) & (sig_df_copy['log2FoldChange'] > 0)],  # Q1: mod negative, exp positive
            sig_df_copy[(sig_df_copy['mod_freq_diff'] < 0) & (sig_df_copy['log2FoldChange'] < 0)],  # Q3: both negative
            sig_df_copy[(sig_df_copy['mod_freq_diff'] > 0) & (sig_df_copy['log2FoldChange'] < 0)]   # Q4: mod positive, exp negative
        ]
        
        # Annotate top 15 entities from each quadrant
        for quad_df in quadrants_for_annotation:
            if not quad_df.empty:
                top_entities = quad_df.nlargest(15, 'distance_from_origin')
                for _, point in top_entities.iterrows():
                    plt.annotate(
                        point[entity_name_col],
                        (point['mod_freq_diff'], point['log2FoldChange']),
                        xytext=(5, 5),
                        textcoords='offset points',
                        fontsize=7,
                        alpha=0.9,
                        arrowprops=dict(arrowstyle='-', color='gray', alpha=0.6, lw=0.5)
                    )
        
        # Add reference lines and labels
        plt.axhline(0, color='grey', linestyle='--')
        plt.axvline(0, color='grey', linestyle='--')
        plt.title(f'{entity_label} Expression vs. {modtype} Difference - Correlations')
        plt.xlabel(f'{modtype} Frequency Difference')
        plt.ylabel(f'Log2 Fold Change in {entity_label} Expression')
        
        # Legend for quadrants (colors) - outside plot
        quad_legend = [mlines.Line2D([], [], color=colors[i], marker='o', linestyle='None', 
                                     markersize=10, label=quadrants[i]['title']) for i in range(4)]
        legend = plt.legend(handles=quad_legend, title='Quadrant', loc='upper left', bbox_to_anchor=(1.02, 1))
        legend.get_frame().set_facecolor('none')
        legend.get_frame().set_edgecolor('none')
        plt.tight_layout()
        
        # Save the plot
        mod_output_dir = os.path.join(output_dir, modtype)
        os.makedirs(mod_output_dir, exist_ok=True)
        filename = f'{operational_level}_expression_{modtype}_correlation_quadrants_single.png'
        plt.savefig(os.path.join(mod_output_dir, filename))
        plt.close()



def plot_top50_genes_with_most_number_of_significant_modifications(
    data_dict: dict,
    output_dir: str,
    operational_level: str = 'genome'
):
    """
    Plots the top genes/transcripts with the most number of significant modifications.
    Creates a cleaner visualization focusing on the most important entities.
    
    Parameters
    ----------
    data_dict : dict
        Dictionary containing 'modification', 'expression', and 'annotation' DataFrames
    output_dir : str
        Directory to save output plots
    operational_level : str
        Either 'genome' for gene-level or 'transcriptome' for transcript-level analysis
    """
    # Load data
    modification_df = data_dict.get('modification')
    expression_df = data_dict.get('expression')
    annotation_file = data_dict.get('annotation')   

    # Determine entity name column based on operational level
    entity_name_col = 'transcript_name' if operational_level == 'transcriptome' else 'gene_name'
    entity_label = 'Transcript' if operational_level == 'transcriptome' else 'Gene'
    entity_label_plural = 'Transcripts' if operational_level == 'transcriptome' else 'Genes'
    
    # Determine the modification type to filter on based on available types in the modification dataframe
    available_mod_types = modification_df['mod_type'].unique()
    
    # All plots will be saved in a new directory in the outputdir
    output_dir = os.path.join(output_dir, 'expression_and_modification_analysis')
    os.makedirs(output_dir, exist_ok=True)

    # Iterate over available modification types and create separate plots for each
    for modtype in available_mod_types:
        # Filter modification dataframe for specific modification type
        modification_df_filtered = modification_df[modification_df['mod_type'] == modtype].copy()

        # Create position tokens based on operational level
        if operational_level == 'genome':
            # Genome level: use chromosome coordinates
            annotation_file['positions'] = (
                annotation_file['chrom'].astype(str) + ":" +
                annotation_file['start'].astype(str) + ":" +    
                annotation_file['end'].astype(str) + ":" +
                annotation_file['strand'].astype(str) + ":" +
                annotation_file['mod_type'].astype(str)
            )
        else:  # transcriptome
            # Transcript level: use transcript_id coordinates
            annotation_file['positions'] = (
                annotation_file['transcript_id'].astype(str) + ":" +
                annotation_file['start'].astype(str) + ":" +
                annotation_file['end'].astype(str) + ":" +
                annotation_file['strand'].astype(str) + ":" +
                annotation_file['mod_type'].astype(str)
            )
            
            # Reformat modification positions to match annotation format
            modification_df_filtered['positions'] = (
                modification_df_filtered['id'].str.split('|').str[0] + ":" +
                modification_df_filtered['start'].astype(str) + ":" +
                modification_df_filtered['end'].astype(str) + ":" +
                modification_df_filtered['strand'].astype(str) + ":" +
                modification_df_filtered['mod_type'].astype(str)
            )
        
        # Associate entity names (gene_name or transcript_name) for modification positions
        modification_df_filtered = modification_df_filtered.merge(
            annotation_file[['positions', entity_name_col]],
            on='positions',
            how='left'
        )
        
        # Drop rows where entity_name is NA
        modification_df_filtered = modification_df_filtered.dropna(subset=[entity_name_col])
        
        # Merge modification and expression data on entity_name
        merged_df = pd.merge(
            modification_df_filtered,
            expression_df[[entity_name_col, 'log2FoldChange', 'padj']],
            on=entity_name_col,
            how='left',
            suffixes=('_mod', '_exp')
        )
        
        # Add significance column: True if both padj_mod and padj_exp < 0.05
        merged_df['all significance'] = (merged_df['padj_mod'] < 0.05) & (merged_df['padj_exp'] < 0.05) 
        
        # Only keep rows where both expression and modification are significant
        sig_df = merged_df[merged_df['all significance']].copy()
        
        # Drop rows with missing values in required columns
        sig_df = sig_df.dropna(subset=['log2FoldChange', 'mod_freq_diff'])
        
        # Count number of significant modifications per entity
        sig_mod_counts = sig_df.groupby(entity_name_col).size().reset_index(name='significant_mod_count')
        
        # Get top 30 entities with most significant modifications for cleaner visualization
        top_entities_info = sig_mod_counts.nlargest(30, 'significant_mod_count')
        top_entities = top_entities_info[entity_name_col]
        top_df = sig_df[sig_df[entity_name_col].isin(top_entities)].copy()
        
        if top_df.empty:
            print(f"WARNING: No significant {entity_label_plural.lower()} with modifications found for {modtype}")
            continue 
            
        # Add modification count to the dataframe for plotting
        top_df = top_df.merge(sig_mod_counts, on=entity_name_col, how='left')
        
        # Create a more sophisticated plot
        plt.figure(figsize=(14, 10))
        
        # Create a scatter plot with color representing modification count
        # Use a color gradient based on modification count
        scatter = plt.scatter(
            top_df['mod_freq_diff'],
            top_df['log2FoldChange'],
            s=100,  # Fixed point size for all points
            c=top_df['significant_mod_count'],  # Color by modification count
            cmap='viridis',  # Use viridis colormap (perceptually uniform)
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )
        
        # Add colorbar to show modification count scale
        cbar = plt.colorbar(scatter, shrink=0.8)
        cbar.set_label('Number of Significant Modifications', rotation=270, labelpad=20)
        
        # Create a summary table of top entities and show it as text
        top_entities_ranked = top_entities_info.head(10)  # Show top 10 in text
        summary_text = f"Top 10 {entity_label_plural} by Modification Count:\n"
        for idx, (_, row) in enumerate(top_entities_ranked.iterrows(), 1):
            summary_text += f"{idx:2d}. {row[entity_name_col]} ({row['significant_mod_count']} mods)\n"
        
        # Add text box with top entities summary
        plt.text(0.02, 0.98, summary_text, transform=plt.gca().transAxes, 
                verticalalignment='top', fontsize=9, 
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='gray'))
        
        # Annotate only the top 10 entities to avoid overcrowding
        top_10_entities = top_entities_info.head(10)[entity_name_col]
        for entity in top_10_entities:
            entity_data = top_df[top_df[entity_name_col] == entity]
            if not entity_data.empty:
                # Find the point that's most extreme (furthest from origin in normalized space)
                entity_data_copy = entity_data.copy()
                x_normalized = (entity_data_copy['mod_freq_diff'] - entity_data_copy['mod_freq_diff'].mean()) / entity_data_copy['mod_freq_diff'].std() if entity_data_copy['mod_freq_diff'].std() > 0 else 0
                y_normalized = (entity_data_copy['log2FoldChange'] - entity_data_copy['log2FoldChange'].mean()) / entity_data_copy['log2FoldChange'].std() if entity_data_copy['log2FoldChange'].std() > 0 else 0
                entity_data_copy['distance_from_origin'] = np.sqrt(x_normalized**2 + y_normalized**2)
                
                # Select the most extreme point for this entity
                extreme_point = entity_data_copy.loc[entity_data_copy['distance_from_origin'].idxmax()]
                mod_count = int(extreme_point['significant_mod_count'])
                rank = list(top_10_entities).index(entity) + 1
                
                # Use smart positioning to avoid overlap
                offset_x = 15 if extreme_point['mod_freq_diff'] >= 0 else -15
                offset_y = 10 if extreme_point['log2FoldChange'] >= 0 else -10
                ha = 'left' if extreme_point['mod_freq_diff'] >= 0 else 'right'
                
                plt.annotate(
                    f'#{rank} {entity}\n({mod_count} mods)',
                    (extreme_point['mod_freq_diff'], extreme_point['log2FoldChange']),
                    xytext=(offset_x, offset_y),
                    textcoords='offset points',
                    fontsize=9,
                    fontweight='bold',
                    color='black',
                    ha=ha,
                    va='center',
                    arrowprops=dict(arrowstyle='->', color='black', alpha=0.8, lw=1.5)
                )
        
        plt.axhline(0, color='grey', linestyle='--', alpha=0.7)
        plt.axvline(0, color='grey', linestyle='--', alpha=0.7)
        plt.title(f'Top 30 {entity_label_plural} with Most Significant {modtype} Modifications', fontsize=14, pad=20)
        plt.xlabel(f'{modtype} Frequency Difference', fontsize=12)
        plt.ylabel(f'Log2 Fold Change in {entity_label} Expression', fontsize=12)
        
        # Add grid for better readability
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        # Save the plot in a directory named after the modification type, create new directory if it does not exist
        mod_output_dir = os.path.join(output_dir, modtype)
        os.makedirs(mod_output_dir, exist_ok=True)
        plt.savefig(os.path.join(mod_output_dir, f'{operational_level}_top30_{entity_label_plural.lower()}_most_significant_{modtype}_modifications.png'), dpi=300, bbox_inches='tight')
        plt.close()