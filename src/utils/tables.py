import pandas as pd
from pathlib import Path
import os

def create_latex_table(df, output_path, index=False):
    os.makedirs(Path(output_path).parent, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(df.to_latex(index=index))
        
def format_mean_std(mean_val, std_val):
    return f"{mean_val:.4f} ± {std_val:.4f}"
