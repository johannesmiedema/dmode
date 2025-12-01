import os
import logging

logger = logging.getLogger(__name__)

# Global dictionary mapping modification type names to their base codes
BASE_MODIFICATION_TYPE_DICT = {
    "m6A": "a",
    "Am": "69426", 
    "Ino": "17596",
    "pseU": "17802",
    #"psU":"17802",
    "Um": "19227",
    "Gm": "19229",
    "Cm": "19228",
    "m5C": "m"
}


def generate_report_if_possible(output_folder: str):
    """
    Attempt to generate an HTML report from the output folder.
    This is called at the end of each analysis command. Non-fatal: failures are logged but don't stop execution.
    """
    try:
        from dmode.report.generate_report import generate_html_report
        # Get the parent folder (where all analyses are stored)
        parent_folder = os.path.dirname(output_folder)
        if not parent_folder or parent_folder == output_folder:
            parent_folder = output_folder
        
        report_path = generate_html_report(parent_folder)
        print(f"\n✓ HTML report generated: {report_path}")
        print(f"  Open in browser: file://{os.path.abspath(report_path)}\n")
    except Exception as e:
        # Non-fatal: just print a warning
        print(f"\nNote: Could not generate HTML report: {e}\n")

def get_modification_codes(modification_types, dmode_object):
    """
    Get modification codes based on user input or auto-detect from data.
    
    Parameters
    ----------
    modification_types : list or None
        List of modification type names (keys from BASE_MODIFICATION_TYPE_DICT)
        or None to auto-detect from data
    dmode_object : DmodE
        DmodE object containing preprocessed data
        
    Returns
    -------
    list
        List of modification codes (base codes) to analyze
    """
    if modification_types:
        # Convert modification type names to codes
        modification_codes = []
        for mod_type in modification_types:
            if mod_type in BASE_MODIFICATION_TYPE_DICT:
                modification_codes.append(BASE_MODIFICATION_TYPE_DICT[mod_type])
            else:
                logger.warning(f"Warning: Unknown modification type '{mod_type}'. Available types: {list(BASE_MODIFICATION_TYPE_DICT.keys())}")
        return modification_codes
    else:
        # Auto-detect modification types from data
        present_modifications = []
        
        # Check gene-level data
        if hasattr(dmode_object, 'diff_gene_mod_dataframe_condition_dict'):
            for df_list in dmode_object.diff_gene_mod_dataframe_condition_dict.values():
                for df in list(df_list.values()):
                    present_modifications.append(list(set(df['modified base code'].to_list())))

        if hasattr(dmode_object, 'basic_gene_mod_dataframe_condition_dict'):
            for df_list in dmode_object.basic_gene_mod_dataframe_condition_dict.values():
                for df in list(df_list.values()):
                    present_modifications.append(list(set(df['modified base code'].to_list())))
        
        # Check transcript-level data
        if hasattr(dmode_object, 'diff_transcript_mod_dataframe_condition_dict'):
            for df_list in dmode_object.diff_transcript_mod_dataframe_condition_dict.values():
                for df in list(df_list.values()):
                    present_modifications.append(list(set(df['modified base code'].to_list())))

        if hasattr(dmode_object, 'basic_transcript_mod_dataframe_condition_dict'):
            for df_list in dmode_object.basic_transcript_mod_dataframe_condition_dict.values():
                for df in list(df_list.values()):
                    present_modifications.append(list(set(df['modified base code'].to_list())))
        
        present_modifications = [x for xs in present_modifications for x in xs]
        return list(set(present_modifications))

def filter_dmode_data_by_modification(dmode_object, modification_codes):
    """
    Filter DmodE object data to include only specified modification types.
    
    Parameters
    ----------
    dmode_object : DmodE
        DmodE object containing preprocessed data
    modification_codes : list
        List of modification codes to keep
        
    Returns
    -------
    None
        Modifies the dmode_object in place
    """
    if not modification_codes:
        return  # No filtering needed
        
    # Filter gene-level modification data if it exists
    if hasattr(dmode_object, 'diff_gene_mod_dataframe_condition_dict'):
        for condition, df_dict in dmode_object.diff_gene_mod_dataframe_condition_dict.items():
            for sample, df in df_dict.items():
                # Filter dataframe to only include specified modification codes
                filtered_df = df[df['modified base code'].isin(modification_codes)]
                dmode_object.diff_gene_mod_dataframe_condition_dict[condition][sample] = filtered_df
    
    # Filter transcript-level modification data if it exists
    if hasattr(dmode_object, 'diff_transcript_mod_dataframe_condition_dict'):
        for condition, df_dict in dmode_object.diff_transcript_mod_dataframe_condition_dict.items():
            for sample, df in df_dict.items():
                # Filter dataframe to only include specified modification codes
                filtered_df = df[df['modified base code'].isin(modification_codes)]
                dmode_object.diff_transcript_mod_dataframe_condition_dict[condition][sample] = filtered_df
    
    print(f"Filtered data to include only modification types: {modification_codes}")


