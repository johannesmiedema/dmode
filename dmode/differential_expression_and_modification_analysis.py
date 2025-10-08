import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
import os
from scipy.stats import linregress

def gene_expression_vs_modification_differcence_scatterplot(
        data_dict: dict,
        output_dir: str,
        log2fc_threshold: float = 0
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
        plt.legend(handles=significance_legend_elements, title='Significances', loc='upper right')
        plt.grid(True)
        plt.tight_layout()
        #Save the plot in a directory named after the modification type, create new directory if it does not exist
        mod_output_dir = os.path.join(output_dir, modtype)
        os.makedirs(mod_output_dir, exist_ok=True)
        plt.savefig(os.path.join(mod_output_dir, f'gene_expression_vs_{modtype}_difference_scatterplot_combined.png'))
        plt.close()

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
                
                plt.axhline(0, color='grey', linestyle='--')
                plt.axvline(0, color='grey', linestyle='--')
                plt.title(f'Gene Expression vs. {modtype} Frequency Difference - {title}')
                plt.xlabel(f'{modtype} Frequency Difference')
                plt.ylabel('Log2 Fold Change in Gene Expression')
                
                plt.grid(True)
                plt.tight_layout()
                # Save the plot in a directory named after the modification type, create new directory if it does not exist
                mod_output_dir = os.path.join(output_dir, modtype)
                os.makedirs(mod_output_dir, exist_ok=True)
                plt.savefig(os.path.join(mod_output_dir, f'gene_expression_vs_{modtype}_difference_scatterplot_{cat_name}.png'))
                plt.close()


def expression_modification_correlation_scatterplot(
        data_dict: dict,
        output_dir: str,
        log2fc_threshold: float = 0
):
    
    """
    Plots a scatterplot comparing gene expression and modification differences per quadrant (1. LOG2FC > 0 & MOD_DIFF > 0, 2. LOG2FC < 0 & MOD_DIFF < 0, 3. LOG2FC > 0 & MOD_DIFF < 0, 4. LOG2FC < 0 & MOD_DIFF > 0),
    only for significant genes/modifications (padj < 0.05)
    1. Quadrant: positive correlation (both upregulated)
    2. Quadrant: positive correlation (both downregulated)
    3. Quadrant: negative correlation (gene upregulated, modification downregulated)
    4. Quadrant: negative correlation (gene downregulated, modification upregulated)

    Four different plots are generated, one for each quadrant, and saved separately.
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
        # Only keep rows where both gene expression and modification are significant
        sig_df = merged_df[merged_df['all significance']].copy()
        # Drop rows with missing values in required columns
        sig_df = sig_df.dropna(subset=['log2FoldChange', 'mod_freq_diff'])
        # Define quadrants
        quadrants = [
            {'name': 'Q1_mod_down_gene_up', 'cond': (sig_df['log2FoldChange'] > 0) & (sig_df['mod_freq_diff'] < 0), 'title': 'Quadrant 1: Mod Down, Gene Up'},
            {'name': 'Q2_both_up', 'cond': (sig_df['log2FoldChange'] > 0) & (sig_df['mod_freq_diff'] > 0), 'title': 'Quadrant 2: Both Up'},
            {'name': 'Q3_both_down', 'cond': (sig_df['log2FoldChange'] < 0) & (sig_df['mod_freq_diff'] < 0), 'title': 'Quadrant 3: Both Down'},
            {'name': 'Q4_gene_down_mod_up', 'cond': (sig_df['log2FoldChange'] < 0) & (sig_df['mod_freq_diff'] > 0), 'title': 'Quadrant 4: Gene Down, Mod Up'},
        ]
        # Marker shapes for mod_type
        unique_mod_types = sig_df['mod_type'].unique()
        markers = ['o', 's', 'D', '^', 'v', '<', '>', 'P', 'X', '*', 'h', 'H', 'd', 'p']
        marker_map = {mod: markers[i % len(markers)] for i, mod in enumerate(unique_mod_types)}
        plt.figure(figsize=(12, 10))
        scatter_handles = []
        # Plot all points, colored by quadrant
        # Scientific color palette for quadrants (colorblind-friendly)
        colors = ['#0072B2', '#009E73', '#E69F00', '#D55E00']  # Blue, Green, Orange, Red
        for idx, quad in enumerate(quadrants):
            quad_df = sig_df[quad['cond']]
            for mod in unique_mod_types:
                sub_df = quad_df[quad_df['mod_type'] == mod]
                if not sub_df.empty:
                    plt.scatter(
                        sub_df['mod_freq_diff'],
                        sub_df['log2FoldChange'],
                        c=colors[idx],
                        marker=marker_map[mod],
                        alpha=1.0,
                        label=f'{mod} ({quad["title"]})',
                        edgecolors='none',
                        zorder=2
                    )
                    if idx == 0:
                        scatter_handles.append(mlines.Line2D([0], [0], marker=marker_map[mod], color='w', label=mod,
                                                            markerfacecolor='gray', markersize=10))
            # Regression analysis for this quadrant
            if not quad_df.empty:
                x = quad_df['mod_freq_diff']
                y = quad_df['log2FoldChange']
                slope, intercept, r_value, p_value, std_err = linregress(x, y)
                x_vals = np.array([x.min(), x.max()])
                y_vals = intercept + slope * x_vals
                plt.plot(x_vals, y_vals, color='black', linestyle='-', linewidth=2, label=f'Regression ({quad["title"]})', zorder=3)
                p_str = f"{p_value:.5f}" if p_value < 0.01 else f"{p_value:.2f}"
                # Place annotation for each quadrant further into the corners
                corners = [(0.01, 0.99), (0.99, 0.99), (0.01, 0.01), (0.99, 0.01)]
                plt.text(corners[idx][0], corners[idx][1],
                         f"{quad['title']}\nr = {r_value:.2f}\np = {p_str}",
                         transform=plt.gca().transAxes,
                         verticalalignment='top' if corners[idx][1]>0.5 else 'bottom',
                         horizontalalignment='left' if corners[idx][0]<0.5 else 'right',
                         bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
        plt.axhline(0, color='grey', linestyle='--')
        plt.axvline(0, color='grey', linestyle='--')
        plt.title(f'Gene Expression vs. {modtype} Difference - Correlations')
        plt.xlabel(f'{modtype} Frequency Difference')
        plt.ylabel('Log2 Fold Change in Gene Expression')
        # Legend for mod_type (marker shapes) - outside plot
        modtype_legend = plt.legend(handles=scatter_handles, title='mod_type', loc='center left', bbox_to_anchor=(1.02, 0.5))
        plt.gca().add_artist(modtype_legend)
        # Legend for quadrants (colors) - outside plot
        quad_legend = [mlines.Line2D([], [], color=colors[i], marker='o', linestyle='None', markersize=10, label=quadrants[i]['title']) for i in range(4)]
        plt.legend(handles=quad_legend, title='Quadrant', loc='upper left', bbox_to_anchor=(1.02, 1))
        plt.grid(True)
        plt.tight_layout()
        # Save the plot in a directory named after the modification type, create new directory if it does not exist
        mod_output_dir = os.path.join(output_dir, modtype)
        os.makedirs(mod_output_dir, exist_ok=True)
        plt.savefig(os.path.join(mod_output_dir, f'expression_{modtype}_correlation_quadrants_single.png'))
        plt.close()