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
    Convert_bed_to_df,
    DmodE,
    argparse,
    Generate_volcano_plots,
    Generate_volcano_plot_single_chr,
    gtf_to_df
)
import logging
logging.getLogger().setLevel(logging.WARNING)

def fundamental_analysis(args):
    print("### Extract differential modification sites ###")
    if args.metadata != "":
        DmodE_object = DmodE(
            metadata=args.metadata, reference_levels=args.reference_levels
        )
        DmodE_object.Preprocess_Data(args.minimum_coverage, args.minimum_mod_frequency)
        DmodE_object.Diff_mod_expression(output_folder=args.output_folder,correction_method=args.pvalue_correction)
    elif args.data_files != [] and args.conditions != []:
        DmodE_object = DmodE(
            data_files=args.data_files,conditions=args.conditions, reference_levels=args.reference_levels
        )
        DmodE_object.Preprocess_Data(args.minimum_coverage, args.minimum_mod_frequency)
        DmodE_object.Diff_mod_expression(output_folder=args.output_folder,correction_method=args.pvalue_correction)
    else:
        raise ValueError("You must provide a tab separated metadata sheet or a list with the data filepaths and conditions to run the analysis!")
    return DmodE_object

def analysis_command(args):
    DmodE_object = fundamental_analysis(args)


def volcano_plot_command(args):
    DmodE_object = fundamental_analysis(args)
    print("### Generate volcano plot ###")
    for comparison in DmodE_object.comparisons_dict.keys():
        if args.chrom == "":
            fig1 = Generate_volcano_plot_single_chr(
                "", DmodE_object.comparisons_dict[comparison], alpha=args.alpha
            )
            fig2 = Generate_volcano_plots(
                DmodE_object.chr_names,
                DmodE_object.comparisons_dict[comparison],
                alpha=args.alpha,
            )

            if args.output_folder != "":
                os.makedirs(args.output_folder, exist_ok=True)
                os.makedirs(f"{args.output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{args.output_folder}/{comparison}/{comparison}_all_chromosomes_in_one_volcano_plot.png"
                )
                fig2.savefig(
                    f"{args.output_folder}/{comparison}/{comparison}_all_chromosomes_grid_volcano_plot.png"
                )
        else:
            fig1 = Generate_volcano_plot_single_chr(
                args.chrom, DmodE_object.comparisons_dict[comparison], alpha=args.alpha
            )
            if args.output_folder != "":
                os.makedirs(args.output_folder, exist_ok=True)
                os.makedirs(f"{args.output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{args.output_folder}/{comparison}/{args.chrom}_{comparison}_volcano_plot.png"
                )


def position_extraction_command(args):
    DmodE_object = fundamental_analysis(args)
    print("### Collect significant differentially modified positions ###")
    for comparison in DmodE_object.comparisons_dict.keys():
        ref_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        if args.chrom == "":
            DmodE_object.Extract_significant_positions(
                ref_level=ref_level,
                cond_level=cond_level,
                alpha=args.alpha,
                chr="",
                output_folder=args.output_folder,
            )
        else:
            DmodE_object.Extract_significant_positions(
                ref_level=ref_level,
                cond_level=cond_level,
                alpha=args.alpha,
                chr=args.chrom,
                output_folder=args.output_folder,
            )


def gene_extraction_command(args):
    DmodE_object = fundamental_analysis(args)
    print("### Associate gene ids to significant differentially modified positions ###")
    gtf_df = gtf_to_df(args.gtf_file)
    for comparison in DmodE_object.comparisons_dict.keys():
        ref_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        DmodE_object.Extract_significant_genes(
            gtf_df=pd.DataFrame(gtf_df),
            ref_level=ref_level,
            cond_level=cond_level,
            alpha=args.alpha,
            genes_only=True,
            output_folder=args.output_folder,
        )


def all_command(args):
    DmodE_object = fundamental_analysis(args)
    print("### Generate volcano plots ###")
    print(DmodE_object.comparisons_dict.keys())
    for comparison in DmodE_object.comparisons_dict.keys():
        print(args.output_folder)
        if args.chrom == "":
            fig1 = Generate_volcano_plot_single_chr(
                "", DmodE_object.comparisons_dict[comparison], alpha=args.alpha
            )
            fig2 = Generate_volcano_plots(
                DmodE_object.chr_names,
                DmodE_object.comparisons_dict[comparison],
                alpha=args.alpha,
            )

            if args.output_folder != "":
                os.makedirs(args.output_folder, exist_ok=True)
                os.makedirs(f"{args.output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{args.output_folder}/{comparison}/{comparison}_all_chromosomes_in_one_volcano_plot.png"
                )
                fig2.savefig(
                    f"{args.output_folder}/{comparison}/{comparison}_all_chromosomes_grid_volcano_plot.png"
                )
        else:
            fig1 = Generate_volcano_plot_single_chr(
                args.chrom, DmodE_object.comparisons_dict[comparison], alpha=args.alpha
            )
            if args.output_folder != "":
                os.makedirs(args.output_folder, exist_ok=True)
                os.makedirs(f"{args.output_folder}/{comparison}", exist_ok=True)
                fig1.savefig(
                    f"{args.output_folder}/{comparison}/{args.chrom}_{comparison}_volcano_plot.png"
                )
    print("### Collect significant differentially modified positions ###")
    for comparison in DmodE_object.comparisons_dict.keys():
        ref_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        if args.chrom == "":
            DmodE_object.Extract_significant_positions(
                ref_level=ref_level,
                cond_level=cond_level,
                alpha=args.alpha,
                chr="",
                output_folder=args.output_folder,
            )
        else:
            DmodE_object.Extract_significant_positions(
                ref_level=ref_level,
                cond_level=cond_level,
                alpha=args.alpha,
                chr=args.chrom,
                output_folder=args.output_folder,
            )
    print("### Associate gene ids to significant differentially modified positions ###")
    gtf_df = gtf_to_df(args.gtf_file)
    for comparison in DmodE_object.comparisons_dict.keys():
        ref_level = comparison.split("_VS_")[0]
        cond_level = comparison.split("_VS_")[1]
        DmodE_object.Extract_significant_genes(
            gtf_df=pd.DataFrame(gtf_df),
            ref_level=ref_level,
            cond_level=cond_level,
            alpha=args.alpha,
            genes_only=True,
            output_folder=args.output_folder,
        )

def main():
    parser = argparse.ArgumentParser(
        prog="dmode",
        description="DModE: A command line tool for differential modification site analysis",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: analysis
    analysis_parser = subparsers.add_parser("analysis", help="Analyse the dataset and retrieve unfiltered tables")
    analysis_parser.add_argument(
        "--metadata",
        "-m",
        dest="metadata",
        type=str,
        help="Path to metadatafile carrying the columns File and Condition",
        default=""
    )
    analysis_parser.add_argument(
        "--data-files",
        "-d",
        dest="data_files",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions as well.",
        default=[]
    )
    analysis_parser.add_argument(
        "--conditions",
        "-c",
        dest="conditions",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here. When using this option you need to mention data-files as well.",
        default=[]
    )
    analysis_parser.add_argument(
        "--reference_levels",
        "-r",
        dest="reference_levels",
        nargs="+",
        type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    analysis_parser.add_argument(
        "--coverage_filter",
        "-f",
        dest="minimum_coverage",
        type=int,
        help="Define a minimum coverage",
        default=20,
    )
    analysis_parser.add_argument(
        "--frequency_filter",
        "-q",
        dest="minimum_mod_frequency",
        type=int,
        help="Define a minimum modification frequency",
        default=10,
    )
    analysis_parser.add_argument(
        "--p_value_correction",
        "-v",
        dest="pvalue_correction",
        type=str,
        help="Select a pvalue correction method. (SLIM (Significance Level-based Iterative Method) or bh (Benjamini-Hochberg))",
        default="SLIM",
    )
    analysis_parser.add_argument(
        "--output_folder",
        "-o",
        dest="output_folder",
        type=str,
        help="Path to output folder",
        default="",
    )
    analysis_parser.set_defaults(func=analysis_command)

    # Subcommand: plot volcano
    volcano_parser = subparsers.add_parser(
        "volcano_plot", help="Generate volcano plots for all or specific chromosomes"
    )
    volcano_parser.add_argument(
        "--metadata",
        "-m",
        dest="metadata",
        type=str,
        help="Path to metadatafile carrying the columns File and Condition",
        default=""
    )
    volcano_parser.add_argument(
        "--data-files",
        "-d",
        dest="data_files",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions as well.",
        default=[]
    )
    volcano_parser.add_argument(
        "--conditions",
        "-c",
        dest="conditions",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here. When using this option you need to mention data-files as well.",
        default=[]
    )
    volcano_parser.add_argument(
        "--reference_levels",
        "-r",
        dest="reference_levels",
        nargs="+",
        type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    volcano_parser.add_argument(
        "--coverage_filter",
        "-f",
        dest="minimum_coverage",
        type=int,
        help="Define a minimum coverage",
        default=20,
    )
    volcano_parser.add_argument(
        "--frequency_filter",
        "-q",
        dest="minimum_mod_frequency",
        type=int,
        help="Define a minimum modification frequency",
        default=10,
    )
    volcano_parser.add_argument(
        "--p_value_correction",
        "-v",
        dest="pvalue_correction",
        type=str,
        help="Select a pvalue correction method. (SLIM (Significance Level-based Iterative Method) or bh (Benjamini-Hochberg))",
        default="SLIM",
    )
    volcano_parser.add_argument(
        "--alpha",
        "-a",
        dest="alpha",
        type=float,
        help="Provide a thershold for statistical tests",
        default=0.05,
    )
    volcano_parser.add_argument(
        "--chromosome",
        "-x",
        dest="chrom",
        type=str,
        help="Provide a chromosome of interest occuring in your dataset.",
        default=[]
    )
    volcano_parser.add_argument(
        "--output_folder",
        "-o",
        dest="output_folder",
        help="Path to output folder",
        default="",
    )
    volcano_parser.set_defaults(func=volcano_plot_command)

    # Subcommand: extract significant positions
    pos_parser = subparsers.add_parser(
        "position_extraction", help="Extract all genome positions of significant differentially modified sites"
    )
    pos_parser.add_argument(
        "--metadata",
        "-m",
        dest="metadata",
        type=str,
        help="Path to metadatafile carrying the columns File and Condition",
        default=""
    )
    pos_parser.add_argument(
        "--data-files",
        "-d",
        dest="data_files",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions as well.",
        default=[]
    )
    pos_parser.add_argument(
        "--conditions",
        "-c",
        dest="conditions",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here. When using this option you need to mention data-files as well.",
        default=[]
    )
    pos_parser.add_argument(
        "--reference_levels",
        "-r",
        dest="reference_levels",
        nargs="+",
        type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    pos_parser.add_argument(
        "--coverage_filter",
        "-f",
        dest="minimum_coverage",
        type=int,
        help="Define a minimum coverage",
        default=20,
    )
    pos_parser.add_argument(
        "--frequency_filter",
        "-q",
        dest="minimum_mod_frequency",
        type=int,
        help="Define a minimum modification frequency",
        default=10,
    )
    pos_parser.add_argument(
        "--p_value_correction",
        "-v",
        dest="pvalue_correction",
        type=str,
        help="Select a pvalue correction method. (SLIM (Significance Level-based Iterative Method) or bh (Benjamini-Hochberg))",
        default="SLIM",
    )
    pos_parser.add_argument(
        "--chromosome",
        "-x",
        dest="chrom",
        type=str,
        help="Provide a chromosome of interest occuring in your dataset.",
        default=""
    )
    pos_parser.add_argument(
        "--alpha",
        "-a",
        dest="alpha",
        type=float,
        help="Provide a thershold for statistical tests",
        default=0.05,
    )
    pos_parser.add_argument(
        "--output_folder",
        "-o",
        dest="output_folder",
        type=str,
        help="Path to output folder",
        default="",
    )
    pos_parser.set_defaults(func=position_extraction_command)

    # Subcommand: extract significant genes
    gene_extraction_parser = subparsers.add_parser(
        "gene_extraction", help="Associate significant differentially modified sites with genes"
    )
    gene_extraction_parser.add_argument(
        "--metadata",
        "-m",
        dest="metadata",
        type=str,
        help="Path to metadatafile carrying the columns File and Condition",
        default=""
    )
    gene_extraction_parser.add_argument(
        "--data-files",
        "-d",
        dest="data_files",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions as well.",
        default=[]
    )
    gene_extraction_parser.add_argument(
        "--conditions",
        "-c",
        dest="conditions",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here. When using this option you need to mention data-files as well.",
        default=[]
    )
    gene_extraction_parser.add_argument(
        "--reference_levels",
        "-r",
        dest="reference_levels",
        nargs="+",
        type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    gene_extraction_parser.add_argument(
        "--coverage_filter",
        "-f",
        dest="minimum_coverage",
        type=int,
        help="Define a minimum coverage",
        default=20,
    )
    gene_extraction_parser.add_argument(
        "--frequency_filter",
        "-q",
        dest="minimum_mod_frequency",
        type=int,
        help="Define a minimum modification frequency",
        default=10,
    )
    gene_extraction_parser.add_argument(
        "--p_value_correction",
        "-v",
        dest="pvalue_correction",
        type=str,
        help="Select a pvalue correction method. (SLIM (Significance Level-based Iterative Method) or bh (Benjamini-Hochberg))",
        default="SLIM",
    )
    gene_extraction_parser.add_argument(
        "--alpha",
        "-a",
        dest="alpha",
        type=float,
        help="Provide a thershold for statistical tests",
        default=0.05,
    )
    gene_extraction_parser.add_argument(
        "--gtf-file",
        "-g",
        dest="gtf_file",
        type=str,
        help="Path to gtf file of genome the data was aligned to.",
        default=""
    )
    gene_extraction_parser.add_argument(
        "--output_folder",
        "-o",
        dest="output_folder",
        type=str,
        help="Path to output folder",
        default="",
    )
    gene_extraction_parser.set_defaults(func=gene_extraction_command)

    # Subcommand: Run all submodules
    all_parser = subparsers.add_parser("all", help="Run all above mentioned analytical steps in a single command")
    all_parser.add_argument(
        "--metadata",
        "-m",
        dest="metadata",
        type= str,
        help="Path to metadatafile carrying the columns File and Condition",
        default=""
    )
    all_parser.add_argument(
        "--data-files",
        "-d",
        dest="data_files",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single file separately here. When using this option you need to mention conditions as well.",
        default=[]
    )
    all_parser.add_argument(
        "--conditions",
        "-c",
        dest="conditions",
        nargs="+",
        type=str,
        help="Instead of providing a metadata file list every single condition of a sample separately here. When using this option you need to mention data-files as well.",
        default=[]
    )
    all_parser.add_argument(
        "--reference_levels",
        "-r",
        dest="reference_levels",
        nargs="+",
        type=str,
        help="Define which of the provided conditions should be used as a ctrl sample.",
        default=[]
    )
    all_parser.add_argument(
        "--alpha", 
        "-a", 
        dest="alpha",
        type=float, 
        help="Provide a thershold for statistical tests",
        default=0.01
    )
    all_parser.add_argument(
        "--gtf-file",
        "-g",
        dest="gtf_file",
        type=str,
        help="Path to gtf file of genome the data was aligned to.",
        default=""
    )
    all_parser.add_argument(
        "--chromosome",
        "-x",
        dest="chrom",
        type=str,
        help="Provide a chromosome of interest occuring in your dataset.",
        default=""
    )
    all_parser.add_argument(
        "--coverage_filter",
        "-f",
        dest="minimum_coverage",
        type=int,
        help="Define a minimum coverage",
        default=20
    )
    all_parser.add_argument(
        "--frequency_filter",
        "-q",
        dest="minimum_mod_frequency",
        type=int,
        help="Define a minimum modification frequency",
        default=10
    )
    all_parser.add_argument(
        "--p_value_correction",
        "-v",
        dest="pvalue_correction",
        type=str,
        help="Select a pvalue correction method. (SLIM (Significance Level-based Iterative Method) or bh (Benjamini-Hochberg))",
        default="SLIM",
    )
    all_parser.add_argument(
        "--output_folder", 
        "-o", 
        dest="output_folder",
        type=str, 
        help="Path to output folder",
        default=""
    )
    all_parser.set_defaults(func=all_command)

    # Parse and run
    args = parser.parse_args()
    args.func(args)
