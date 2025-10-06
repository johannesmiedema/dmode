import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os



def gene_expression_vs_modification_differcence_scatterplot(
        modification_code: str,
        expression_df: pd.DataFrame,
        modification_df: pd.DataFrame,
        output_dir: str
):
    print(modification_code)
    print(expression_df.head())
    print(modification_df.head())

