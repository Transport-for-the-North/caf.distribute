# aggregate trips to MSOA

import re

import pandas as pd
import caf.toolkit as ctk

from pathlib import Path

input_name = "normits"  # "cumbria_local"
aggregation = "cumbria_local_normits_composite" # "lad"  # "normits" #   # "msoa"

# lookup = pd.read_csv(rf"D:\normits\data\lookups\output\{input_name}_to_{aggregation}_lookup.csv")
lookup = pd.read_csv(rf"D:\normits\data\lookups\output\{input_name}_to_composite_lookup.csv")
# lookup = lookup[(lookup["cumbria_local_id"] >= 1000000) & (lookup["cumbria_local_id"] < 2000000)]
zone_correspondence = ctk.translation.ZoneCorrespondence(
    vector = lookup,
    from_col_name = f"{input_name}_id",
    to_col_name = f"{aggregation}_id",
    factors_col_name = f"{input_name}_to_{aggregation}"
)

# Provide output path
demand_folder = Path(r"I:\Prior adjustment\distribution\distribute_outputs\fullrun_06_03_v2")
# Path(r"D:\normits\localisation\distribution\distribute_outputs\car")

output_folder = Path(r"I:\Prior adjustment\distribution\distribute_outputs\fullrun_06_03_v2\cumbria_local_normits_composite")

for p_folder in demand_folder.glob("p*"):
    if not p_folder.is_dir():
        continue

    for subfolder in p_folder.iterdir():
        if not subfolder.is_dir():
            continue

        out_matrix_path = Path(Path(subfolder, f"{aggregation}_matrix.csv"))
        if not out_matrix_path.exists():
            matrix_path = subfolder / "overall_matrix.csv"
            matrix = ctk.io.read_csv_matrix(matrix_path, format_="square")

            matrix_agg = ctk.translation.pandas_matrix_zone_translation(
                matrix=matrix,
                zone_correspondence=zone_correspondence 
                )

            matrix_agg.to_csv(out_matrix_path)
            matrix_agg.to_csv(Path(output_folder, f"{subfolder.name}_composite_matrix.csv"))
