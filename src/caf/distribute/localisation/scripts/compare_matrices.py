from pathlib import Path
from typing import Literal

import pandas as pd
import geopandas as gpd
import numpy as np

import caf.toolkit as ctk
from caf.distribute import utils

# Script to compare local matrix to normits matrix using a composite zoning system
# where the zones are always larger than or equal to either zoning system
# and internal ids in the local zone system are identified by being < 2000000

#### Read data ####
p = "p3"
d = "fr"
ts = "ts1"
m = "m3"
slice_local = f"{d}_{p}_{m}_{ts}"
slice_normits = f"{m}_{p}_{ts}_{d}"

# paths
output_path = r"D:\normits\localisation\distribution\distribute_outputs\car\testing\compare"
lookup_path = r"D:\normits\data\lookups\output"

# matrices
local_path = rf"D:\normits\localisation\distribution\distribute_outputs\car\testing\{p}\{slice_local}\5_od_sec_adj"
local = ctk.io.read_csv(local_path + f"\\{slice_local}_matrix.csv")
local.rename(columns={"o_zon": "cumbria_local_id"}, inplace=True)
local.set_index("cumbria_local_id", inplace=True)

normits_path = rf"I:\Prior adjustment\distribution\distribute_outputs\fullrun_06_03_v2\{p}\{slice_normits}"
normits = ctk.io.read_csv(normits_path + "\\overall_matrix.csv")
normits.rename(columns={"origin": "normits_id"}, inplace=True)
normits.set_index("normits_id", inplace=True)

# lookups
lookup_local_composite = pd.read_csv(Path(lookup_path) / "cumbria_local_to_composite_lookup.csv")
lookup_normits_composite = pd.read_csv(Path(lookup_path) / "normits_to_composite_lookup.csv")

# spatial analysis
local_gdf = gpd.read_file(r"D:\normits\data\zones\cumbria_localisation_zones\zoning_cumbria_local_OA.shp")
normits_gdf = gpd.read_file(r"Y:\Data Strategy\GIS Shapefiles\NorMITs 2024 zone system\NorMITs zone\v3.3\NorMITs_zoning_v3.3.shp")
composite_gdf = gpd.read_file(r"D:\normits\data\zones\cumbria_local_normits_composite\cumbria_local_normits_composite.shp")


#### Functions ####
def aggregate_matrix(
        matrix: pd.DataFrame,
        lookup: pd.DataFrame,
        input_name: str,
        aggregation: str,
        translation_type: Literal["extensive", "intensive"]):
    """Aggregate a matrix based on a lookup table and translation factors.

    You need to type of quantity that is being translated for the aggregation, either "extensive" or "intensive".
    Extensive translations use from_to as the factors column for translating, and these are used for translating
    extensive quantities (totals that add up, such as trips, population, etc.).
    Flipped translations use to_from as the factors column and are generally used for intensive quantities (averages or ratios that do not add up, such as travel cost).


    Parameters
    ----------
    matrix : pd.DataFrame
        Cost matrix to be aggregated
    lookup : pd.DataFrame
        Lookup table for zone aggregation
    input_name : str
        Name of the input zone system
    aggregation : str
        Name of the aggregation zone system
    translation_type : Literal["extensive", "intensive"]
        Translation type to use, either "extensive" or "intensive"

    Returns
    -------
    pd.DataFrame
        Aggregated cost matrix
    """
    if translation_type == "extensive":
        factors_col_name = f"{input_name}_to_{aggregation}"
    elif translation_type == "intensive":
        factors_col_name = f"{aggregation}_to_{input_name}"

    zone_correspondence = ctk.translation.ZoneCorrespondence(
        vector=lookup,
        from_col_name=f"{input_name}_id",
        to_col_name=f"{aggregation}_id",
        factors_col_name=factors_col_name
    )

    agg_matrix = ctk.translation.pandas_matrix_zone_translation(
                matrix=matrix,
                zone_correspondence=zone_correspondence
                )
    return agg_matrix


def difference_matrices(local_matrix, normits_matrix):
    difference = local_matrix - normits_matrix
    perc_difference = ((local_matrix - normits_matrix) / (local_matrix + normits_matrix)) * 100

    return difference, perc_difference


####  Aggregate matrices ####
local_comp = aggregate_matrix(
    matrix=local,
    lookup=lookup_local_composite,
    input_name="cumbria_local",
    aggregation="cumbria_local_normits_composite",
    translation_type="extensive"
)
normits_comp = aggregate_matrix(
    matrix=normits,
    lookup=lookup_normits_composite,
    input_name="normits",
    aggregation="cumbria_local_normits_composite",
    translation_type="extensive"
)


#### Compare aggregated costs ####

## Composite zoning ##
## INTERNAL ONLY ##
# internal ids composite
comp_internal_ids = lookup_local_composite[lookup_local_composite.cumbria_local_id < 2000000].cumbria_local_normits_composite_id
local_comp_int = local_comp.loc[local_comp.index.isin(comp_internal_ids), local_comp.columns.isin(comp_internal_ids)]
normits_comp_int = normits_comp.loc[normits_comp.index.isin(comp_internal_ids), normits_comp.columns.isin(comp_internal_ids)]

output_folder = Path(output_path) / slice_local / "internal"
if not output_folder.exists():
    output_folder.mkdir(parents=True)

local_comp_int.to_csv(output_folder / "local_composite_internal.csv")
normits_comp_int.to_csv(output_folder / "normits_composite_internal.csv")

def log(title, obj=None, file=output_folder / "results.txt"):
    with open(file, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 80 + "\n")
        f.write(f"{title}\n")
        f.write("=" * 80 + "\n")

        if obj is not None:
            if hasattr(obj, "to_string"):
                f.write(obj.to_string())
            else:
                f.write(str(obj))

        f.write("\n\n")

def log_line(text, file=output_folder / "results.txt"):
    with open(file, "a", encoding="utf-8") as f:
        f.write(text + "\n")

log_line("Comparing internal composite matrices for slice " + slice_local)

difference, perc_difference = difference_matrices(local_comp_int, normits_comp_int)
stats = difference.stack().describe()
log("Internal difference matrix statistics: ", stats)

difference.index.name = "origin"
difference.columns.name = "destination"
diff_long = difference.stack().rename("diff")
abs_diff = diff_long.abs()
log("Absolute difference matrix statistics: ", abs_diff.describe(percentiles=[0.9, 0.95, 0.99, 0.999]))

for threshold in [50, 100, 200, 300]:
    n = (abs_diff > threshold).sum()
    pct = n / len(abs_diff) * 100

    log_line(
        f">{threshold:3d} trips : {n:6,d} pairs "
        f"({pct:.3f}%)"
    )

# check OD pairs with largest differences
largest = (
    difference.stack()
    .rename("diff")
    .abs()
    .sort_values(ascending=False)
    .head(1000)
)
log("Largest OD pairs differences", largest.head(20))


# check if some zones are causing most issues
diff_long = diff_long.reset_index()
diff_long["abs_diff"] = diff_long["diff"].abs()
(
    diff_long.groupby("origin")["abs_diff"]
    .mean()
    .sort_values(ascending=False)
    .head(20)
)
log("Top 20 origins causing largest differences", diff_long.groupby("origin")["abs_diff"].mean().sort_values(ascending=False).head(20))
(
    diff_long.groupby("destination")["abs_diff"]
    .mean()
    .sort_values(ascending=False)
    .head(20)
)
log("Top 20 destinations causing largest differences", diff_long.groupby("destination")["abs_diff"].mean().sort_values(ascending=False).head(20))

diag = np.diag(difference)
log("Diagonal (intrazonal) absolute differences statistics", pd.Series(np.abs(diag)).describe())

# RMSE
diff_long = difference.stack()
mae = diff_long.abs().mean()
rmse = np.sqrt((diff_long ** 2).mean())
log_line(f"MAE  = {mae:.2f} trips")
log_line(f"RMSE = {rmse:.2f} trips")

print("done")


# ### Extras ###
# # Differences from one zone to all others, to view in QGIS

# # Choose one zone to check costs from => Keswick
# local_normits_keswick = local_normits.loc[2066008].reset_index().rename(columns={"index": "normits_id", 2066008: "local_keswick_costs"})
# normits_internal_keswick = normits_internal.loc[2066008].reset_index().rename(columns={"index": "normits_id", 2066008: "normits_keswick_costs"})
# local_normits_keswick_gdf = normits_gdf.loc[normits_gdf.normits_id.isin(normits_internal_ids)].merge(local_normits_keswick, how="left", on="normits_id").merge(normits_internal_keswick, how="left", on="normits_id")
# #local_normits_keswick_gdf.to_file(r"D:\normits\localisation\distribution\costs\aggregated\local_normits_keswick_costs_gdf.shp")


# # # local costs from Keswick (middle of internal)
# # # cumbria_local id = 1000146
# # local_keswick = local.loc[1000146].reset_index().rename(columns={"index": "zone_id", 1000146: "keswick_costs"})
# # keswick_costs_gdf = local_gdf.merge(local_keswick, how="left", on="zone_id")
# # #keswick_costs_gdf.to_file(r"D:\normits\localisation\distribution\costs\aggregated\keswick_costs_gdf.shp")

# # # normits id keswick = 2066008
# # normits_keswick = normits.loc[2066008].reset_index().rename(columns={"index": "normits_id", 2066008: "keswick_costs"})
# # keswick_costs_normits_gdf = normits_gdf.merge(normits_keswick, how="left", on="normits_id")
# # #keswick_costs_normits_gdf.to_file(r"D:\normits\localisation\distribution\costs\aggregated\keswick_costs_normits_gdf.shp")
