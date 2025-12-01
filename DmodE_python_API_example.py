#%%
#from dmode.lib.gene_basic_statistics import gene_basic_statistics
#from dmode.lib.metagene_plot import metagene_plot 
#from dmode.lib.transcript_basic_statistics import transcript_basic_statistics
#from dmode.lib.diff_gene_modification import differential_gene_modification_condition_comparison
#from dmode.lib.diff_transcript_modification import differential_transcript_modification_condition_comparison
#from dmode.lib.diff_gene_expression import differential_gene_expression_analysis
#from dmode.lib.diff_transcript_expression import differential_transcript_expression_analysis
#from dmode.lib.diff_gene_expression_and_modification import gene_expression_and_modification_analysis
#from dmode.lib.diff_transcript_expression_and_modification import transcript_expression_and_modification_analysis

from dmode import gene_basic_statistics
from dmode import metagene_plot 
from dmode import transcript_basic_statistics
from dmode import differential_gene_modification_condition_comparison
from dmode import differential_transcript_modification_condition_comparison
from dmode import differential_gene_expression_analysis
from dmode import differential_transcript_expression_analysis
from dmode import gene_expression_and_modification_analysis
from dmode import transcript_expression_and_modification_analysis

#load data
metadata_gene = "/home/alex/Documents/PHD/Demode/test_demode/sample_sheet_fullgene.tsv"
metadata_transc = "/home/alex/Documents/PHD/Demode/test_demode/sample_sheet_fulltranscript.tsv"
metadata_count = "/home/alex/Documents/PHD/Demode/test_demode/sample_sheet_countmatrix.tsv"
metadata_salmon = "/home/alex/Documents/PHD/Demode/test_demode/sample_sheet_salmon.tsv"
gtf_file_path = "/home/alex/Documents/PHD/Demode/LucaDaten/gencode.v49.chr_patch_hapl_scaff.annotation.gtf"
out = "/home/alex/Documents/PHD/Demode/test_demode"

#%%
gene_basic_statistics(out,metadata_gene)

#%%
metagene_plot(output_folder = out,gtf_file = gtf_file_path, metadata = metadata_gene)

#%%
transcript_basic_statistics(output_folder=out, metadata = metadata_transc)

#%%
differential_gene_modification_condition_comparison(output_folder= out,metadata = metadata_gene,
       gtf_file = gtf_file_path,
        reference_levels = ["wt"])
#%%
differential_transcript_modification_condition_comparison(output_folder= out,metadata = metadata_transc,
        gtf_file = gtf_file_path,
        reference_levels = ["wt"])

#%%
differential_gene_expression_analysis(output_folder= out,metadata = metadata_count,
        gtf_file = gtf_file_path,
        reference_levels = ["wt"])

#%%
differential_transcript_expression_analysis(output_folder= out,metadata = metadata_salmon,
        gtf_file = gtf_file_path,
        reference_levels = ["wt"])

#%%
gene_expression_and_modification_analysis(output_folder = out,       
        gtf_file = gtf_file_path,
        reference_levels= ["wt"],
        metadata_count_file = metadata_count,
        metadata_modkit_bed_file = metadata_gene)

#%%
transcript_expression_and_modification_analysis(output_folder = out,       
        gtf_file = gtf_file_path,
        reference_levels= ["wt"],
        metadata_count_file = metadata_salmon,
        metadata_modkit_bed_file = metadata_transc)

