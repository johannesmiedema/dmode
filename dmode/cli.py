from dmode import (
    np,
    pd,
    plt,
    os,
    ttest_ind,
    fisher_exact,
    hypergeom,
    log,
    exp,
    isinf,
    sm,
    f,
    chi2,
    rankdata,
    tqdm,
    convert_bed_to_df,
    DmodE,
    argparse,
    logReg,
    SLIMfunc,
    benjamini_hochberg,
    fisher_exact_test,
    diff_gene_mod_cond_extract_significant_positions,
    diff_gene_mod_cond_extract_significant_genes,
    diff_gene_mod_cond_generate_volcano_plots,
    diff_gene_mod_cond_generate_volcano_plot_single_chr,
    diff_gene_mod_cond_extraction,
    diff_transcript_mod_cond_extract_significant_positions,
    diff_transcript_mod_cond_extract_significant_transcripts,
    diff_transcript_mod_cond_generate_volcano_plot_single_chr,
    diff_transcript_mod_cond_extraction,
    gtf_to_df,
    merge_single_sample_feature_count_tables,
    merge_single_sample_salmon_count_tables,
    prepare_deseq_dataset,
    diff_exp_analysis,
    diff_exp_volcano_plot,
    diff_exp_heatmap_all_conditions,
    diff_exp_ma_plot,
    diff_exp_heatmap_pairwise,
    diff_exp_sample_to_sample_plot,
    generate_PCA_Plot,
    generate_UMAP_plot,
    generate_modsite_barplot,
    generate_modification_distribution_plot,
    generate_modification_violin_plot,
    barplot_intersections_database,
    gene_expression_vs_modification_differcence_scatterplot,
    expression_modification_correlation_scatterplot,
    metagene_body_coverage
)
import logging
logging.getLogger().setLevel(logging.WARNING)



### Functions for gene based differential modification analysis between conditions ###
def diff_gene_mod_fundamental_analysis(args):
    print("### Extract differential modification sites ###")
    if args.metadata != "":
        DmodE_object = DmodE()
        DmodE_object.diff_gene_mod_preprocess_data(metadata=args.metadata, reference_levels=args.reference_levels,coverage_filter=args.minimum_coverage, mod_freq_filter=args.minimum_mod_frequency)
        diff_gene_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=args.output_folder,correction_method=args.pvalue_correction)
    elif args.data_files != [] and args.conditions != []:
        DmodE_object = DmodE()
        DmodE_object.diff_gene_mod_preprocess_data(data_files=args.data_files,conditions=args.conditions,samplenames=args.samplenames,reference_levels=args.reference_levels,coverage_filter=args.minimum_coverage, mod_freq_filter=args.minimum_mod_frequency)
        diff_gene_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=args.output_folder,correction_method=args.pvalue_correction)
    else:
        raise ValueError("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
    return DmodE_object






def differential_gene_modification_condition_comparison(args):
    DmodE_object = diff_gene_mod_fundamental_analysis(args)
    print("### Generate volcano plots ###")
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        if args.chrom == "":
            fig1 = diff_gene_mod_cond_generate_volcano_plot_single_chr(
                "", DmodE_object.diff_gene_mod_comparisons_dict[comparison], alpha=args.alpha
            )
            fig2 = diff_gene_mod_cond_generate_volcano_plots(
                DmodE_object.diff_gene_mod_chr_names,
                DmodE_object.diff_gene_mod_comparisons_dict[comparison],
                alpha=args.alpha,
            )

            if args.output_folder != "":
                os.makedirs(args.output_folder, exist_ok=True)
                os.makedirs(f"{args.output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{args.output_folder}/{comparison}/{comparison}_all_chromosomes_in_one_volcano_plot.png", dpi=500
                )
                fig2.savefig(
                    f"{args.output_folder}/{comparison}/{comparison}_all_chromosomes_grid_volcano_plot.png", dpi=500
                )
        else:
            fig1 = diff_gene_mod_cond_generate_volcano_plot_single_chr(
                args.chrom, DmodE_object.diff_gene_mod_comparisons_dict[comparison], alpha=args.alpha
            )
            if args.output_folder != "":
                os.makedirs(args.output_folder, exist_ok=True)
                os.makedirs(f"{args.output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{args.output_folder}/{comparison}/{args.chrom}_{comparison}_volcano_plot.png",dpi=500
                )
    print("### Collect significant differentially modified positions ###")
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        if args.chrom == "":
            diff_gene_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=args.alpha,
                chr="",
                output_folder=args.output_folder,
            )
        else:
            diff_gene_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=args.alpha,
                chr=args.chrom,
                output_folder=args.output_folder,
            )
    print("### Associate gene ids to significant differentially modified positions ###")
    gtf_df = gtf_to_df(args.gtf_file)
    gtf_df = gtf_df[gtf_df['feature'] == 'gene']   
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        diff_gene_mod_cond_extract_significant_genes(
            dmode_obj=DmodE_object,
            gtf_df=pd.DataFrame(gtf_df),
            ref_level=reference_level,
            cond_level=cond_level,
            alpha=args.alpha,
            genes_only=True,
            output_folder=args.output_folder,
        )





### Functions for transcript based differential modification analysis between conditions ###
def diff_transcript_mod_fundamental_analysis(args):
    print("### Extract differential modification sites ###")
    if args.metadata != "":
        DmodE_object = DmodE()
        DmodE_object.diff_transcript_mod_preprocess_data(metadata=args.metadata, reference_levels=args.reference_levels,coverage_filter=args.minimum_coverage, mod_freq_filter=args.minimum_mod_frequency)
        diff_transcript_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=args.output_folder,correction_method=args.pvalue_correction)
    elif args.data_files != [] and args.conditions != []:
        DmodE_object = DmodE()
        DmodE_object.diff_transcript_mod_preprocess_data(data_files=args.data_files,conditions=args.conditions,samplenames=args.samplenames, reference_levels=args.reference_levels,coverage_filter=args.minimum_coverage, mod_freq_filter=args.minimum_mod_frequency)
        diff_transcript_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=args.output_folder,correction_method=args.pvalue_correction)
    else:
        raise ValueError("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
    return DmodE_object







def differential_transcript_modification_condition_comparison(args):
    DmodE_object = diff_transcript_mod_fundamental_analysis(args)
    print("### Generate volcano plots ###")
    for comparison in DmodE_object.diff_transcript_mod_comparisons_dict.keys():
        if args.chrom == "":
            fig1 = diff_transcript_mod_cond_generate_volcano_plot_single_chr(
                "", DmodE_object.diff_transcript_mod_comparisons_dict[comparison], alpha=args.alpha
            )
            if args.output_folder != "":
                os.makedirs(args.output_folder, exist_ok=True)
                os.makedirs(f"{args.output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{args.output_folder}/{comparison}/{comparison}_all_transcripts_in_one_volcano_plot.png", dpi=500
                )
    print("### Collect significant differentially modified positions ###")
    for comparison in DmodE_object.diff_transcript_mod_comparisons_dict.keys():
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        if args.chrom == "":
            diff_transcript_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=args.alpha,
                chr="",
                output_folder=args.output_folder,
            )
        else:
            diff_transcript_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=args.alpha,
                chr=args.chrom,
                output_folder=args.output_folder,
            )
    print("### Associate gene ids to significant differentially modified positions ###")
    gtf_df = gtf_to_df(args.gtf_file)
    gtf_df = gtf_df[gtf_df['feature'] == 'transcript'] 
    for comparison in DmodE_object.diff_transcript_mod_comparisons_dict.keys():
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        diff_transcript_mod_cond_extract_significant_transcripts(
            dmode_obj=DmodE_object,
            gtf_df=pd.DataFrame(gtf_df),
            ref_level=reference_level,
            cond_level=cond_level,
            alpha=args.alpha,
            genes_only=True,
            output_folder=args.output_folder,
        )






def initialize_gene_expression_analysis(args):
    DmodE_object = DmodE()
    if args.metadata != "":
        counts_df, condition_dict = DmodE_object.diff_gene_exp_preprocess_data(metadata = args.metadata, reference_levels= args.reference_levels, output_folder = args.output_folder)
    else:
        counts_df, condition_dict = DmodE_object.diff_gene_exp_preprocess_data(data_files = args.data_files, conditions = args.conditions, samplenames = args.samplenames, reference_levels= args.reference_levels, output_folder = args.output_folder)
    return DmodE_object, counts_df, condition_dict






### Functions for differential gene expression analysis between conditions ###
def differential_gene_expression_analysis(args):
    DmodE_object, counts_df, condition_dict = initialize_gene_expression_analysis(args)
    conditions = list([str(key) for key in condition_dict.keys()])
    for reference in np.unique(args.reference_levels):
        for condition in np.unique(conditions):
            if condition != reference:
                print(condition, reference)
                result_df = diff_exp_analysis(counts_df = counts_df, ref_level = reference, first_level = condition, condition_dict=condition_dict, alpha = args.alpha, output_folder = args.output_folder, gtf_file=args.gtf_file, operational_level="genome") 
                result_df_temp = pd.DataFrame(result_df)
                diff_exp_volcano_plot(result_df = result_df_temp, output_folder = args.output_folder, pvalue_threshold = args.alpha, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "genome")
                diff_exp_ma_plot(result_df = result_df_temp, output_folder = args.output_folder, pvalue_threshold = args.alpha, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "genome")
                diff_exp_heatmap_pairwise(result_df = result_df_temp, counts_df = counts_df, condition_dict = condition_dict, output_folder = args.output_folder, pvalue_threshold = args.alpha, lfc_threshold = 1, first_level = condition, ref_level = reference, operational_level = "genome")
                diff_exp_heatmap_all_conditions(result_df = result_df_temp, counts_df = counts_df, condition_dict = condition_dict, output_folder = args.output_folder, pvalue_threshold = args.alpha, lfc_threshold = 1,operational_level = "genome")
                diff_exp_sample_to_sample_plot(counts_df = counts_df, output_folder = args.output_folder, operational_level = "genome")





                
def initialize_transcript_expression_analysis(args):
    DmodE_object = DmodE()
    if args.metadata != "":
        counts_df, condition_dict = DmodE_object.diff_transcript_exp_preprocess_data(metadata = args.metadata, reference_levels= args.reference_levels, output_folder = args.output_folder)
    else:
        counts_df, condition_dict = DmodE_object.diff_transcript_exp_preprocess_data(data_files = args.data_files, conditions = args.conditions, samplenames = args.samplenames, reference_levels= args.reference_levels, output_folder = args.output_folder)
    return DmodE_object, counts_df, condition_dict






### Functions for differential transcript expression analysis between conditions ###
def differential_transcript_expression_analysis(args):
    Dmode_object, counts_df, condition_dict = initialize_transcript_expression_analysis(args)
    for reference in np.unique(args.reference_levels):
        for condition in np.unique(args.conditions):
            if condition != reference:
                print(condition, reference)
                result_df = diff_exp_analysis(counts_df = counts_df, ref_level = reference, first_level = condition, condition_dict=condition_dict, alpha = args.alpha, output_folder = args.output_folder, gtf_file=args.gtf_file, operational_level="transcriptome") 
                diff_exp_volcano_plot(result_df = result_df, output_folder = args.output_folder, pvalue_threshold = args.alpha, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "transcriptome")
                diff_exp_ma_plot(result_df = result_df, output_folder = args.output_folder, pvalue_threshold = args.alpha, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "transcriptome")
                diff_exp_heatmap_pairwise(result_df = result_df, counts_df = counts_df, condition_dict = condition_dict, output_folder = args.output_folder, pvalue_threshold = args.alpha, lfc_threshold = 1, first_level = condition, ref_level = reference, operational_level = "transcriptome")
                diff_exp_heatmap_all_conditions(result_df = result_df, counts_df = counts_df, condition_dict = condition_dict, output_folder = args.output_folder, pvalue_threshold = args.alpha, lfc_threshold = 1,operational_level = "transcriptome")
                diff_exp_sample_to_sample_plot(counts_df = counts_df, output_folder = args.output_folder, operational_level = "transcriptome")





def basic_statistics(args):
    DmodE_object = diff_gene_mod_fundamental_analysis(args)
    ### determine possible modification types in all samples which have been preprocessed by condition
    present_modifications = []
    for df_list in DmodE_object.diff_gene_mod_dataframe_condition_dict.values():
        for df in list(df_list.values()):
            present_modifications.append(list(set(df['modified base code'].to_list())))
    present_modifications = [x for xs in present_modifications for x in xs]
    possible_modifications = list(set(present_modifications))
    for possible_mod_code in possible_modifications:
        generate_PCA_Plot(processed_dataframes=DmodE_object.diff_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=args.output_folder,annotate_samples=False)
        generate_UMAP_plot(processed_dataframes=DmodE_object.diff_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=args.output_folder,annotate_samples=False)
        generate_modsite_barplot(processed_dataframes=DmodE_object.diff_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=args.output_folder)
        generate_modification_distribution_plot(processed_dataframes=DmodE_object.diff_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=args.output_folder)
        generate_modification_violin_plot(processed_dataframes=DmodE_object.diff_gene_mod_dataframe_condition_dict,modification_code=possible_mod_code, output_folder=args.output_folder)
        
        if args.rmbase_database_file != "":
            base_modification_type_dict={
            "m6A": "a",
            "Am": "69426",
            "Ino": "17596",
            "psU": "17802",
            "Um": "19227",
            "Gm": "19229",
            "Cm": "19228",
            "m5C": "m"
        }
            rmbase_database = {}
            for database_file in args.rmbase_database_file:
                database_split = database_file.split(":")
                modification_of_split = base_modification_type_dict[database_split[0]]
                database_path_split = database_split[1]
                rmbase_database[modification_of_split] = database_path_split
            print(rmbase_database)
            barplot_intersections_database(processed_dataframes=DmodE_object.diff_gene_mod_dataframe_condition_dict,rmbase_database=rmbase_database,modification_code=possible_mod_code, output_folder=args.output_folder)    
    
    if args.metadata != "":
        data_files = list(pd.read_csv(args.metadata, sep="\t", header=0)["File"])
        conditions = list(
            pd.read_csv(args.metadata, sep="\t", header=0)["Condition"]
        )
        conditions = [str(i) for i in conditions]
        samplenames = list(
            pd.read_csv(args.metadata, sep="\t", header=0)["Sample"]
        )
        samplenames = [str(i) for i in samplenames]
        metagene_body_coverage(gtf_file=args.gtf_file, data_files=data_files, conditions=conditions, samplenames=samplenames, normalization="max", coverage_filter=3, mod_type="a", gene_id="", output_folder=args.output_folder)
        
    else:
        metagene_body_coverage(gtf_file=args.gtf_file, data_files=args.data_files, conditions=args.conditions, samplenames=args.samplenames, normalization="max", coverage_filter=3, mod_type="a", gene_id="", output_folder=args.output_folder)
    
    


def initialize_gene_expression_and_modification_analysis(args):
    print("### Extract differential modification sites ###")
    DmodE_object = DmodE()
    if args.metadata_modkit_file != "" and args.metadata_count_file:
        counts_df, condition_dict = DmodE_object.diff_gene_exp_preprocess_data(metadata = args.metadata_count_file,reference_levels= args.reference_levels, output_folder = args.output_folder)
        DmodE_object.diff_gene_mod_preprocess_data(metadata=args.metadata_modkit_file, reference_levels=args.reference_levels,coverage_filter=args.minimum_coverage, mod_freq_filter=args.minimum_mod_frequency)
        diff_gene_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=args.output_folder,correction_method=args.pvalue_correction)
    elif args.data_count_files != [] and args.data_mod_bed_files != [] and args.conditions != []:
        counts_df, condition_dict = DmodE_object.diff_gene_exp_preprocess_data(data_files = args.data_count_files, conditions = args.conditions, samplenames = args.samplenames, reference_levels= args.reference_levels, output_folder = args.output_folder)
        DmodE_object.diff_gene_mod_preprocess_data(data_files=args.data_mod_bed_files,conditions=args.conditions,samplenames=args.samplenames,reference_levels=args.reference_levels,coverage_filter=args.minimum_coverage, mod_freq_filter=args.minimum_mod_frequency)
        diff_gene_mod_cond_extraction(dmode_obj=DmodE_object,output_folder=args.output_folder,correction_method=args.pvalue_correction)
    else:
        raise ValueError("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
    return DmodE_object, counts_df, condition_dict


def expression_and_modification_analysis(args):
    print("### Combined differential expression and modification analysis between conditions ###")
    DmodE_object, counts_df, condition_dict = initialize_gene_expression_and_modification_analysis(args)
    print("### Generate volcano plots ###")
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        if args.chrom == "":
            fig1 = diff_gene_mod_cond_generate_volcano_plot_single_chr(
                "", DmodE_object.diff_gene_mod_comparisons_dict[comparison], alpha=args.alpha_modification
            )
            fig2 = diff_gene_mod_cond_generate_volcano_plots(
                DmodE_object.diff_gene_mod_chr_names,
                DmodE_object.diff_gene_mod_comparisons_dict[comparison],
                alpha=args.alpha_modification,
            )

            if args.output_folder != "":
                os.makedirs(args.output_folder, exist_ok=True)
                os.makedirs(f"{args.output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{args.output_folder}/{comparison}/{comparison}_all_chromosomes_in_one_volcano_plot.png", dpi=500
                )
                fig2.savefig(
                    f"{args.output_folder}/{comparison}/{comparison}_all_chromosomes_grid_volcano_plot.png", dpi=500
                )
        else:
            fig1 = diff_gene_mod_cond_generate_volcano_plot_single_chr(
                args.chrom, DmodE_object.diff_gene_mod_comparisons_dict[comparison], alpha=args.alpha_modification
            )
            if args.output_folder != "":
                os.makedirs(args.output_folder, exist_ok=True)
                os.makedirs(f"{args.output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{args.output_folder}/{comparison}/{args.chrom}_{comparison}_volcano_plot.png",dpi=500
                )
    print("### Collect significant differentially modified positions ###")
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        if args.chrom == "":
            diff_gene_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=args.alpha_modification,
                chr="",
                output_folder=args.output_folder,
            )
        else:
            diff_gene_mod_cond_extract_significant_positions(
                dmode_obj=DmodE_object,
                ref_level=reference_level,
                cond_level=cond_level,
                alpha=args.alpha_modification,
                chr=args.chrom,
                output_folder=args.output_folder,
            )
    print("### Associate gene ids to significant differentially modified positions ###")
    gtf_df = gtf_to_df(args.gtf_file)
    gtf_df = gtf_df[gtf_df['feature'] == 'gene']   
    for comparison in DmodE_object.diff_gene_mod_comparisons_dict.keys():
        reference_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        diff_gene_mod_cond_extract_significant_genes(
            dmode_obj=DmodE_object,
            gtf_df=pd.DataFrame(gtf_df),
            ref_level=reference_level,
            cond_level=cond_level,
            alpha=args.alpha_modification,
            genes_only=True,
            output_folder=args.output_folder,
        )
    
    conditions = list([str(key) for key in DmodE_object.diff_gene_exp_conditions])
    print(conditions)
    for reference in np.unique(args.reference_levels):
        for condition in np.unique(conditions):
            if condition != reference:
                print(condition, reference)
                result_df = diff_exp_analysis(counts_df = counts_df, ref_level = reference, first_level = condition, condition_dict=condition_dict, alpha = args.alpha_expression, output_folder = args.output_folder, gtf_file=args.gtf_file, operational_level="genome") 
                result_df_temp = pd.DataFrame(result_df)
                print(result_df_temp)
                diff_exp_volcano_plot(result_df = result_df_temp, output_folder = args.output_folder, pvalue_threshold =args.alpha_expression, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "genome")
                diff_exp_ma_plot(result_df = result_df_temp, output_folder = args.output_folder, pvalue_threshold = args.alpha_expression, lfc_threshold = 1, ref_level = reference, first_level = condition, operational_level = "genome")
                diff_exp_heatmap_pairwise(result_df = result_df_temp, counts_df = counts_df, condition_dict = condition_dict, output_folder = args.output_folder, pvalue_threshold = args.alpha_expression, lfc_threshold = 1, first_level = condition, ref_level = reference, operational_level = "genome")
                diff_exp_heatmap_all_conditions(result_df = result_df_temp, counts_df = counts_df, condition_dict = condition_dict, output_folder = args.output_folder, pvalue_threshold = args.alpha_expression, lfc_threshold = 1,operational_level = "genome")
                diff_exp_sample_to_sample_plot(counts_df = counts_df, output_folder = args.output_folder, operational_level = "genome")
    
    comparison_dirs = [d for d in os.listdir(args.output_folder) if os.path.isdir(os.path.join(args.output_folder, d)) and '_VS_' in d]
    if not comparison_dirs:
        print(f"[ERROR] No subdirectories with gene expression / modification testing from dmode found in {args.output_folder}.")
        print("Please run differential gene expression and modification analysis first!")
        return
    comparison_data = {}
    for comp_dir in comparison_dirs:
        comp_path = os.path.join(args.output_folder, comp_dir)
        mod_file = os.path.join(comp_path, f"{comp_dir}_diff_gene_mod.tsv")
        annotation_file = os.path.join(comp_path, f"{comp_dir}_diff_gene_mod_genes.tsv")
        exp_file = os.path.join(comp_path, f"{comp_dir}_genome_diff_expression_results.tsv")
        mod_df = None
        exp_df = None
        if not os.path.exists(mod_file):
            print(f"[ERROR] No Modification Analysis file found in {comp_dir}")
        else:
            mod_df = pd.read_csv(mod_file, sep='\t')
        if not os.path.exists(exp_file):
            print(f"[ERROR] No differential Gene Expression file found in {comp_dir}")
        else:
            exp_df = pd.read_csv(exp_file, sep='\t')
        if not os.path.exists(annotation_file):
            print(f"[ERROR] No annotatet modification sites file found in {comp_dir}")
        else:
            annotation_df = pd.read_csv(annotation_file, sep='\t')    
        comparison_data = {'modification': mod_df, 'expression': exp_df, 'annotation': annotation_df}
        if mod_df is not None and exp_df is not None:
            print(f"Loaded: {comp_dir}")
            gene_expression_vs_modification_differcence_scatterplot(comparison_data, args.output_folder)
            try:
                expression_modification_correlation_scatterplot(comparison_data, args.output_folder)
            except ValueError:
                print("Regression scatterplot could not be calculated from the data.")
                



def main():
    parser = argparse.ArgumentParser(
        prog="dmode",
        description="DModE: A command line tool for differential modification site analysis",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    ## Basic statistics of modification data ##
    basic_statistics_parser = subparsers.add_parser("basic_statistics", help="Compute basic statistics of samples")
    basic_statistics_parser.add_argument(
        "--metadata","-m",dest="metadata",type= str,
        help="Path to metadatafile carrying the columns File and Condition",
        default=""
    )
    basic_statistics_parser.add_argument(
        "--data-files","-d",dest="data_files",nargs="+",type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions and data-files as well.",
        default=[]
    )
    basic_statistics_parser.add_argument(
        "--conditions","-c",dest="conditions",nargs="+",type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here. When using this option you need to mention data-files and samplnames as well.",
        default=[]
    )
    basic_statistics_parser.add_argument(
        "--samplenames","-s",dest="samplenames",nargs="+",type=str,
        help="Instead of providing a metadata file list every single sample of a sample separately here. When using this option you need to mention data-files and conditions as well.",
        default=[]
    )
    basic_statistics_parser.add_argument(
        "--reference_levels","-r",dest="reference_levels",nargs="+",type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    basic_statistics_parser.add_argument(
        "--alpha", "-a", dest="alpha",type=float, help="Provide a thershold for statistical tests",
        default=0.01
    )
    basic_statistics_parser.add_argument(
        "--gtf_file","-g",dest="gtf_file",type=str,help="Path to gtf file of genome the data was aligned to.",
        default=""
    )
    basic_statistics_parser.add_argument(
        "--chromosome","-x",dest="chrom",type=str,
        help="Provide a chromosome of interest occuring in your dataset.",
        default=""
    )
    basic_statistics_parser.add_argument(
        "--coverage_filter","-f",dest="minimum_coverage",type=int,
        help="Define a minimum coverage",
        default=20
    )
    basic_statistics_parser.add_argument(
        "--frequency_filter","-q",dest="minimum_mod_frequency",type=int,
        help="Define a minimum modification frequency",
        default=10
    )
    basic_statistics_parser.add_argument(
        "--p_value_correction","-v",dest="pvalue_correction",type=str,
        help="Select a pvalue correction method. (SLIM (Significance Level-based Iterative Method) or bh (Benjamini-Hochberg))",
        default="SLIM",
    )
    basic_statistics_parser.add_argument(
        "--output_folder", "-o", dest="output_folder",type=str,help="Path to output folder",
        default=""
    )
    basic_statistics_parser.add_argument(
        "--rmbase_database_file", "-b", dest="rmbase_database_file",nargs="+",type=str, 
        help="Path to RMBase database file in bed format to compare your modification sites to known modification sites.",
        default=""
    )
    basic_statistics_parser.set_defaults(func=basic_statistics)

    #### Parser for differential genome based modification analysis between conditions ####
    diff_gene_mod_cond_comparison_parser = subparsers.add_parser("diff_genome_modification_condition_comparison", help="Determines differential modification sites between conditions and generates volcano plots.")
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--metadata","-m",dest="metadata",type= str,
        help="Path to metadatafile carrying the columns File and Condition",
        default=""
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--data-files","-d",dest="data_files",nargs="+",type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions and samplenames as well.",
        default=[]
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--conditions","-c",dest="conditions",nargs="+",type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here. When using this option you need to mention data-files and samplenames as well.",
        default=[]
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--samplenames","-s",dest="samplenames",nargs="+",type=str,
        help="Instead of providing a metadata file list every single samplename of a sample separately here. When using this option you need to mention data-files and condition as well.",
        default=[]
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--reference_levels","-r",dest="reference_levels",nargs="+",type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--alpha", "-a", dest="alpha",type=float, help="Provide a thershold for statistical tests",
        default=0.01
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--gtf_file","-g",dest="gtf_file",type=str,help="Path to gtf file of genome the data was aligned to.",
        default=""
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--chromosome","-x",dest="chrom",type=str,
        help="Provide a chromosome of interest occuring in your dataset.",
        default=""
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--coverage_filter","-f",dest="minimum_coverage",type=int,
        help="Define a minimum coverage",
        default=20
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--frequency_filter","-q",dest="minimum_mod_frequency",type=int,
        help="Define a minimum modification frequency",
        default=10
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--p_value_correction","-v",dest="pvalue_correction",type=str,
        help="Select a pvalue correction method. (SLIM (Significance Level-based Iterative Method) or bh (Benjamini-Hochberg))",
        default="SLIM",
    )
    diff_gene_mod_cond_comparison_parser.add_argument(
        "--output_folder", "-o", dest="output_folder",type=str,help="Path to output folder",
        default=""
    )
    diff_gene_mod_cond_comparison_parser.set_defaults(func=differential_gene_modification_condition_comparison)


    ####Parser for differential transcriptome based modification analysis between conditions ####
    diff_transcript_mod_cond_comparison_parser = subparsers.add_parser("diff_transcript_modification_condition_comparison", help="Determines differential modification sites between conditions and generates volcano plots.")
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--metadata","-m",dest="metadata",type= str,
        help="Path to metadatafile carrying the columns File and Condition",
        default=""
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--data-files","-d",dest="data_files",nargs="+",type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions as well.",
        default=[]
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--conditions","-c",dest="conditions",nargs="+",type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here. When using this option you need to mention data-files as well.",
        default=[]
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--samplenames","-s",dest="samplenames",nargs="+",type=str,
        help="Instead of providing a metadata file list every single samplename of a sample separately here. When using this option you need to mention data-files and condition as well.",
        default=[]
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--reference_levels","-r",dest="reference_levels",nargs="+",type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--alpha", "-a", dest="alpha", type=float, 
        help="Provide a thershold for statistical tests",
        default=0.01
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--gtf_file", "-g", dest="gtf_file", type=str,
        help="Path to gtf file of genome the data was aligned to.",
        default=""
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--gene_of_interest", "-x", dest="chrom", type=str,
        help="Provide a gene of interest occuring in your dataset.",
        default=""
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--coverage_filter", "-f", dest="minimum_coverage", type=int,
        help="Define a minimum coverage",
        default=20
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--frequency_filter", "-q", dest="minimum_mod_frequency", type=int,
        help="Define a minimum modification frequency",
        default=10
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--p_value_correction","-v",dest="pvalue_correction",type=str,
        help="Select a pvalue correction method. (SLIM (Significance Level-based Iterative Method) or bh (Benjamini-Hochberg))",
        default="SLIM",
    )
    diff_transcript_mod_cond_comparison_parser.add_argument(
        "--output_folder", "-o", dest="output_folder", type=str, 
        help="Path to output folder",
        default=""
    )
    diff_transcript_mod_cond_comparison_parser.set_defaults(func=differential_transcript_modification_condition_comparison)



    ####Parser for differential gene expression analysis between conditions ####
    diff_gene_exp_cond_comparison_parser = subparsers.add_parser("diff_gene_expression_analysis", help="Pydeseq2 based differential gene expression analysis between conditions and generates volcano plots, heatmaps and sample to sample plots.")
    diff_gene_exp_cond_comparison_parser.add_argument(
        "--metadata", "-m", dest="metadata", type= str,
        help="Path to metadatafile carrying the columns File, Sample and Condition",
        default=""
    )
    diff_gene_exp_cond_comparison_parser.add_argument(
        "--data-files", "-d", dest="data_files", nargs="+", type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions as well.",
        default=[]
    )
    diff_gene_exp_cond_comparison_parser.add_argument(
        "--conditions", "-c", dest="conditions", nargs="+", type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here.",
        default=[]
    )
    diff_gene_exp_cond_comparison_parser.add_argument(
        "--samplenames", "-s", dest="samplenames", nargs="+", type=str,
        help="Samplenames for the provided data files.",
        default=[]
    )
    diff_gene_exp_cond_comparison_parser.add_argument(
        "--reference_level", "-r", dest="reference_levels", nargs="+", type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    diff_gene_exp_cond_comparison_parser.add_argument(
        "--alpha", "-a", dest="alpha", type=float, 
        help="Provide a threshold for statistical tests",
        default=0.01
    )
    diff_gene_exp_cond_comparison_parser.add_argument(
        "--gtf-file", "-g", dest="gtf_file", type=str,
        help="Path to gtf file of genome the data was aligned to.",
        default=""
    )
    diff_gene_exp_cond_comparison_parser.add_argument(
        "--output_folder", "-o", dest="output_folder", type=str, 
        help="Path to output folder", 
        default=""
    )
    diff_gene_exp_cond_comparison_parser.set_defaults(func=differential_gene_expression_analysis)


    #### Differential transcript expression analysis between conditions ####
    diff_transcript_exp_cond_comparison_parser = subparsers.add_parser("diff_transcript_expression_analysis", help="Pydeseq2 based differential transcript expression analysis between conditions and generates volcano plots, heatmaps and sample to sample plots.")

    diff_transcript_exp_cond_comparison_parser.add_argument(
        "--metadata","-m",dest="metadata",type= str,
        help="Path to metadatafile carrying the columns File, Sample and Condition",
        default=""
    )
    diff_transcript_exp_cond_comparison_parser.add_argument(
        "--data-files","-d",dest="data_files",nargs="+",type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions as well.",
        default=[]
    )
    diff_transcript_exp_cond_comparison_parser.add_argument(
        "--conditions","-c",dest="conditions",nargs="+",type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here.",
        default=[]
    )
    diff_transcript_exp_cond_comparison_parser.add_argument(
        "--samplenames","-s",dest="samplenames",nargs="+",type=str,
        help="Samplenames for the provided data files.",
        default=[]
    )
    diff_transcript_exp_cond_comparison_parser.add_argument(
        "--reference_level","-r",dest="reference_levels",nargs="+",type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    diff_transcript_exp_cond_comparison_parser.add_argument(
        "--alpha", "-a", dest="alpha", type=float, help="Provide a threshold for statistical tests",
        default=0.01
    )
    diff_transcript_exp_cond_comparison_parser.add_argument(
        "--gtf-file", "-g", dest="gtf_file", type=str,
        help="Path to gtf file of genome the data was aligned to.",
        default=""
    )
    diff_transcript_exp_cond_comparison_parser.add_argument(
        "--output_folder", "-o", dest="output_folder", type=str, 
        help="Path to output folder",
        default=""
    )
    diff_transcript_exp_cond_comparison_parser.set_defaults(func=differential_transcript_expression_analysis)

    
    ## Expression and modification analysis (Genome based)##
    expression_and_modification_analysis_parser = subparsers.add_parser("expression_and_modification_analysis", help="Combined differential expression and modification analysis between conditions")

    expression_and_modification_analysis_parser.add_argument(
        "--metadata_count_file","-m",dest="metadata_count_file",type= str,
        help="Path to metadatafile for FeatureCounts tables carrying the columns File, Sample and Condition",
        default=""
    )
    expression_and_modification_analysis_parser.add_argument(
        "--metadata_modkit_bed_file","-n",dest="metadata_modkit_file",type= str,
        help="Path to metadatafile for Modkit bed files carrying the columns File, Sample and Condition",
        default=""
    )
    
    expression_and_modification_analysis_parser.add_argument(
        "--data-count-files","-d",dest="data_count_files",nargs="+",type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention modkit based bed files, conditions and samplenames as well.",
        default=[]
    )
    
    expression_and_modification_analysis_parser.add_argument(
        "--data-mod-bed-files","-D",dest="data_mod_bed_files",nargs="+",type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention feture count based count files, conditions and samplenames as well.",
        default=[]
    )
    
    expression_and_modification_analysis_parser.add_argument(
        "--conditions","-c",dest="conditions",nargs="+",type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here. When using this option you need to mention data-files and samplenames as well.",
        default=[]
    )
    expression_and_modification_analysis_parser.add_argument(
        "--samplenames","-s",dest="samplenames",nargs="+",type=str,
        help="Instead of providing a metadata file list every single samplename of a sample separately here. When using this option you need to mention data-files and condition as well.",
        default=[]
    )
    expression_and_modification_analysis_parser.add_argument(
        "--reference_levels","-r",dest="reference_levels",nargs="+",type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    expression_and_modification_analysis_parser.add_argument(
        "--alpha_modification", "-a", dest="alpha_modification",type=float, help="Provide a thershold for statistical tests on differential modification",
        default=0.01
    )
    expression_and_modification_analysis_parser.add_argument(
        "--alpha_expression", "-A", dest="alpha_expression",type=float, help="Provide a thershold for statistical tests on differential expression",
        default=0.01
    )
    expression_and_modification_analysis_parser.add_argument(
        "--gtf_file","-g",dest="gtf_file",type=str,help="Path to gtf file of genome the data was aligned to.",
        default=""
    )
    expression_and_modification_analysis_parser.add_argument(
        "--chromosome","-x",dest="chrom",type=str,
        help="Provide a chromosome of interest occuring in your dataset.",
        default=""
    )
    expression_and_modification_analysis_parser.add_argument(
        "--coverage_filter","-f",dest="minimum_coverage",type=int,
        help="Define a minimum coverage",
        default=20
    )
    expression_and_modification_analysis_parser.add_argument(
        "--frequency_filter","-q",dest="minimum_mod_frequency",type=int,
        help="Define a minimum modification frequency",
        default=10
    )
    expression_and_modification_analysis_parser.add_argument(
        "--p_value_correction","-v",dest="pvalue_correction",type=str,
        help="Select a pvalue correction method for modification detection. (SLIM (Significance Level-based Iterative Method) or bh (Benjamini-Hochberg))",
        default="SLIM",
    )
    expression_and_modification_analysis_parser.add_argument(
        "--output_folder", "-o", dest="output_folder",type=str,help="Path to output folder",
        default=""
    )
    expression_and_modification_analysis_parser.set_defaults(func=expression_and_modification_analysis)
    
    
    # Parse and run
    args = parser.parse_args()
    args.func(args)
