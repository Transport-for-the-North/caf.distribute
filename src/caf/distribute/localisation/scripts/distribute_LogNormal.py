"""
Implementation of a self-calibrating multi area gravity model with
post ME furness adjustment.
"""

# Built-Ins
import logging
import os
import pathlib

# Third Party
import caf.base as cb
import pandas as pd
from caf.distribute import cost_functions, furness, gravity_model, utils
from caf.toolkit.concurrency import multiprocess
from caf.toolkit.config_base import BaseConfig

# Local Imports
from caf.mat.matrices import MatrixFiles, MatrixType

_ADJ_CHOICE_CONFIG = {
    (True, False, False, False): ("0_dist_adj", ["dist"]),
    (True, True, True, False): ("1_dist_od_adj", ["dist", "origin", "dest"]),
    (True, True, True, True): ("2_dist_od_sec_adj", ["dist", "origin", "dest", "sec"]),
    (True, False, False, True): ("3_dist_sec_adj", ["dist", "sec"]),
    (False, True, True, False): ("4_od_adj", ["origin", "dest"]),
    (False, True, True, True): ("5_od_sec_adj", ["origin", "dest", "sec"]),
    (False, False, False, True): ("6_sec_adj", ["sec"]),
}

# # # CONSTANTS # # #
LOG = logging.getLogger(__name__)


class DistributeConf(BaseConfig):
    """
    Configuration dataclass for the distribute module, defining all necessary parameters
    and file paths for executing the 4D constraint gravity model with post ME furness
    adjustment.
    This class is designed to be loaded from a YAML configuration file
    (distribute_config.yml) and provides structured access to all configuration options
    used in the main execution flow.

    Attributes - data types are defined in code, descriptions are provided in comments
    ----------
    internal_only: Flag indicating whether to restrict processing to internal zones only.
    mode_subset : Subset of modes to include in the run.
    timeperiod_subset : Subset of time periods to include in the run.
    purpose_subset : Subset of purposes to include in the run.
    direction_subset : Subset of directions to include in the run.
    tld_lookup_path : File path to the TLD lookup CSV file.
    zone_system : Name of the zoning system used for matrices.
    sector_system : Name of the sector system used for related zone system.
    zone_to_sector_lookup : Dictionary containing the file path and column mapping for
                            the zone to sector lookup CSV.
    adj_target_matrices : Dictionary containing configuration for sector target matrices,
                          including naming order, folder path, and filename template.
    cost_files : Dictionary containing configuration for cost matrix files, including
                naming order, folder path, and filename template.
    tld_files : Dictionary containing configuration for TLD files, including naming
                order, folder path, and filename template.
    trip_ends : Dictionary containing file paths for trip ends data, including production
                and attraction vectors for NHB and HB (fr and to).
    gm_run_name : Identifier name for the gravity model run, used in output naming.
    output_path : Root output directory where results will be written.
    run_options : Dictionary specifying which steps to execute (run_gm, run_adjust).
    adj_target_options : Dictionary specifying adjustment target options (triple_targ,
                         o_target, d_target, sec_target) with apply flag
                         and max_cap value.
    max_process : Maximum number of processes for parallel execution.
    """

    internal_only: bool
    mode_subset: int | list[int]
    timeperiod_subset: int | list[int]
    purpose_subset: int | list[int]
    direction_subset: int | list[int]
    tld_lookup_path: pathlib.Path
    zone_system: str
    sector_system: str
    zone_to_sector_lookup: dict[str, pathlib.Path | list[str]]
    adj_target_matrices: dict[str, pathlib.Path | list[str]]
    cost_files: dict[str, list[str] | pathlib.Path | str]
    tld_files: dict[str, list[str] | pathlib.Path | str]
    trip_ends: dict[str, pathlib.Path]
    gm_run_name: str
    output_path: pathlib.Path
    run_options: dict[str, bool]
    adj_target_options: dict[str, dict[str, bool | int]]
    max_process: int


# pylint: disable=too-many-locals
def seg_furness(
    current_slice,
    cost_distributions,
    constraint_area_trans,
    sector_target_furnessed: pd.DataFrame,
    calib_gm: gravity_model.MultiAreaGravityModelCalibrator,
    out_dir: pathlib.Path,
    tld_lookup: pd.Series,
    run_gm: bool,
    run_adjust: bool,
    adj_target_options: dict[str, tuple[bool, int]],
):
    """
    Execute gravity model calibration and/or Furness adjustment for a given slice,
    outputs results and relevant diagnostic files to the specified output directory.
    Designed to be run in parallel across multiple slices.

    Parameters
    ----------
    current_slice : dict-like
        Slice object containing slice-specific information. Must have methods
        generate_name() and get(key) for extracting slice identifier and purpose.
    cost_distributions : object
        Cost distribution object with a distributions attribute containing
        distribution data for gravity model calibration.
    constraint_area_trans : pd.DataFrame
        DataFrame mapping zone IDs (normits_id) to sector IDs (noham_sector_id).
    sector_target_furnessed : pd.DataFrame
        Sector target matrix containing target values by origin and destination sector
        for the adjustment algorithm.
    calib_gm : gravity_model.MultiAreaGravityModelCalibrator
        Calibrated or pre-configured gravity model object used for calibration
        and distribution calculations.
    out_dir : pathlib.Path
        Root output directory where results will be written. Results are
        then organized by purpose subdirectories.
    tld_lookup : pd.Series
        Series mapping internal zone indices to zone names/IDs for matrix indexing.
    run_gm : bool
        If True, execute gravity model calibration.
        If False, load existing overall_matrix.csv from output directory.
    run_adjust : bool
        If True, execute Furness adjustment algorithm on seed/gravity model matrix.
    adj_target_options : dict[str, tuple[bool, int]]
        Dictionary specifying which adjustment targets to apply. Keys correspond to
        target names (e.g., 'triple_targ', 'o_target', 'd_target', 'sec_target'),
        values are tuples of (apply: bool, max_cap: value).


    Returns
    -------
    None
        Results are written directly to disk in output directories organized by
        purpose, slice and adjustment type.
    """

    slice_name = current_slice.generate_name()
    purpose = f"p{current_slice.get('p')}"
    os.makedirs(os.path.join(out_dir, purpose), exist_ok=True)
    csv_logging_path = out_dir / purpose / f"{slice_name}_log.csv"
    output_path = out_dir / purpose / slice_name
    band_targets, band_lookup = calib_gm.multi_props(cost_distributions.distributions)
    band_targets.index.names = ["area", "band_start", "band_end"]
    used = pd.MultiIndex.from_frame(
        band_lookup.reset_index()[["area", "band_start", "band_end"]].drop_duplicates()
    )
    dropped = band_targets.drop(used).sum()
    LOG.warning(
        "Total demand dropped from band targets due to missing in band_lookup: %s",
        dropped.sum(),
    )

    band_targets = band_targets.loc[used]
    ### sectoral constraint ###
    sec_look = constraint_area_trans.sort_values(by="cumbria_local_id").set_index(
        "cumbria_local_id"
    )["cumbria_local_normits_composite_id"]
    full_ind = (
        band_lookup.reset_index()
        .merge(sec_look, left_on="o_zon", right_index=True)
        .rename(columns={"cumbria_local_normits_composite_id": "o_sec"})
    )
    full_ind = full_ind.merge(sec_look, left_on="d_zon", right_index=True).rename(
        columns={"cumbria_local_normits_composite_id": "d_sec"}
    )

    if run_gm:
        gravity_model_results, dists = calib_gm.calibrate(  # pylint: disable=unused-variable
            cost_distributions,
            csv_logging_path,
            output_path,
            gravity_model.GMCalibParams(furness_jac=True, ftol=1e-2, xtol=1e-2),
            return_distributions=True,
        )
    if run_adjust:
        # check which options were set to true and output into the correction folder
        # also identify which array indices correspond to which targets in the adjust() outputs
        choice_key = tuple(option[0] for option in adj_target_options.values())
        folder_name, factor_names = _ADJ_CHOICE_CONFIG[choice_key]
        adjustment_path = output_path / folder_name
        os.makedirs(adjustment_path, exist_ok=True)
        raw_factors_output_dict = {
            i: adjustment_path / f"{slice_name}_{name}_adj_raw.csv"
            for i, name in enumerate(factor_names)
        }
        if run_gm:
            mat = pd.DataFrame(calib_gm.achieved_distribution)
            mat = mat.set_index(tld_lookup)
            mat.columns = tld_lookup
        else:
            mat = pd.read_csv(os.path.join(output_path, "overall_matrix.csv"), index_col=0)
            mat.columns = mat.columns.astype(int)

        mat = mat.stack()
        mat.index.names = ["o_zon", "d_zon"]
        mat.name = "demand"

        reindexer = full_ind.set_index(["o_zon", "d_zon"])
        seed_mat = (
            reindexer.join(mat)
            .set_index(["area", "band_start", "band_end", "o_sec", "d_sec"], append=True)
            .squeeze()
        )
        triple_targ = band_targets
        sec_target = sector_target_furnessed.stack()
        sec_target.index.names = ["o_sec", "d_sec"]

        o_target = pd.Series(calib_gm.row_targets, index=calib_gm.cost_matrix_df.index)
        o_target.index.name = "o_zon"
        d_target = pd.Series(calib_gm.col_targets, index=calib_gm.cost_matrix_df.columns)
        d_target.index.name = "d_zon"

        # pre-furness checks
        row_seed = mat.groupby("o_zon").sum()
        col_seed = mat.groupby("d_zon").sum()

        target_map = {
            "triple_targ": triple_targ,
            "o_target": o_target,
            "d_target": d_target,
            "sec_target": sec_target,
        }
        targets = [
            furness.adj_input(target_map[targ], True, option[1])
            for targ, option in adj_target_options.items()
            if option[0]
        ]
        final_mat, adj_factors = furness.adjust(seed_mat, targets)
        final_mat = final_mat.reset_index(
            level=["o_sec", "d_sec", "band_start", "band_end", "area"], drop=True
        ).unstack(level="d_zon")

        row_diff = final_mat.sum(axis=1).to_frame()
        row_diff.columns = ["final_achieved"]
        row_diff["target"] = o_target
        row_diff["seed"] = row_seed
        col_diff = final_mat.sum().to_frame()
        col_diff.columns = ["final_achieved"]
        col_diff["target"] = d_target
        col_diff["seed"] = col_seed
        te_comp = pd.concat({"rows": row_diff, "cols": col_diff}, axis=1)

        # output files
        te_comp.to_csv(adjustment_path / f"{slice_name}_te_comp.csv")
        final_mat.to_csv(adjustment_path / f"{slice_name}_matrix.csv")
        for i, out_filename in raw_factors_output_dict.items():
            adj_factors[i].to_csv(out_filename)

    # # is this on cost_distributions or on self.achieved distribution?
    # results = calib_gm.triple_run(
    #                cost_distributions,
    #                csv_logging_path,
    #                output_path,
    #                furness_tol=1e-6,
    #                xamax=2)

    # # TEMP CODE
    # df = pd.DataFrame(
    # {key: value.summary for key, value in results.items()}
    # )

    # df.to_csv(os.path.join(output_path, f"{slice_name}_triple_run_summary.csv"))


# pylint: disable=too-many-arguments
def _4d_constraint_gravity_model(
    row_trip_ends: cb.DVector,
    col_trip_ends: cb.DVector,
    name: str,
    tlds: dict[str, pathlib.Path],
    tld_zones: pd.Series,
    cost_matrix: MatrixFiles,
    constraint_area_trans: pd.DataFrame,
    sector_target_matrix: MatrixFiles,
    out_dir: pathlib.Path,
    run_gm: bool,
    run_adjust: bool,
    adj_target_options: dict[str, tuple[bool, int]],
    max_process: int,
):
    """
    Execute a 4D constraint gravity model with optional calibration and adjustment.
    This function processes trip distribution data using a gravity model approach,
    handling multiple time periods (and applying sector-level constraints and
    adjustments). It prepares inputs for parallel processing of gravity model
    calibration and furness adjustments using seg_furness().

    Parameters
    ----------
    row_trip_ends : cb.DVector
        Origin (row) trip ends vector with segmentation information.
    col_trip_ends : cb.DVector
        Destination (column) trip ends vector with segmentation information.
    name : str
        Identifier name for the gravity model run.
    tlds : dict[str, pathlib.Path]
        Dictionary mapping segment identifiers to Trip Length Distribution (TLD)
        file paths.
    tld_zones : pd.Series
        Series containing TLD zone information indexed by zone identifiers.
    cost_matrix : MatrixFiles
        Cost matrix object containing distance file information.
    constraint_area_trans : pd.DataFrame
        Translation/mapping dataframe between normits_id and noham_sector_id for
        spatial constraint areas.
    sector_target_matrix : MatrixFiles
        MatrixFiles object for target matrices for sector-level constraint targets.
    calibrate : bool
        Flag indicating whether to calibrate the gravity model (currently unused).
    out_dir : pathlib.Path
        Output directory path for results.
    run_gm : bool
        Flag to execute gravity model; if False, disables multiprocessing.
    run_adjust : bool
        Flag to execute post-gravity model adjustments.
    adj_target_options : dict[str, tuple[bool, int]]
        Dictionary specifying which adjustment targets to apply. Keys correspond to
        target names (e.g., 'triple_targ', 'o_target', 'd_target', 'sec_target'),
        values are tuples of (apply: bool, max_cap: value).
    max_process : int
        Maximum number of processes for parallel execution.
        Will be set to 0 if run_gm is False (no calibrate) as reading multiple files
        into the same variable causes issues with multiprocessing.
        Value recommendations:
            2 is recommended for full runs due to RAM constraints (usage can spike
                to 50-60GB),
            3-4 can be used for testing individual time periods.

    Returns
    -------
    None
        Results are written to out_dir through seg_furness() and multiprocessing callback.

    Raises
    ------
    ValueError
        If run_adjust is True but no adjustment targets are enabled in
        adj_target_options.

    Warnings
    --------
    - Sector target matrix is rescaled by row sum ratio, potentially overwriting
      furness adjustment results.
    - The calibrate parameter is defined but not utilized in function logic.
    - Empty adj_target_options dict will raise ValueError if run_adjust=True.

    Notes
    -----
    - Processing occurs iteratively per segment slice from row_trip_ends.
    - Distance distributions are calculated using logarithmic normal cost function.
    - Furness adjustment is applied at sector level before gravity model execution.
    - Multiprocessing count is conditional on run_gm flag.
    """
    # check if adjust was set to True and at least one of the adjustment targets was set to True, if not raise error
    if run_adjust and not any(adj_target_options.values()):
        raise ValueError(
            "At least one adjustment target must be set to True if run_adjust is True."
        )

    inputs = []
    for current_slice in row_trip_ends.segmentation.iter_slices():
        row = row_trip_ends.get_slice(current_slice)
        col = col_trip_ends.get_slice(current_slice)
        LOG.info(
            "Difference between the input trip end productions and attractions: %s, as a percentage of the input productions: %s%%",
            row.sum() - col.sum(),
            (row.sum() - col.sum()) / row.sum() * 100,
        )
        cost = cost_matrix.get_matrix(
            current_slice.aggregate(cost_matrix.segmentation.naming_order)
        )

        # infill intrazonal costs and restore row/col labels
        # change from meters to kms to match tld if needed
        cost_index = cost.data.index
        cost_columns = cost.data.columns
        cost_infill = pd.DataFrame(utils.infill_cost_matrix(cost.data.to_numpy()))
        cost_infill.index = cost_index
        cost_infill.columns = cost_columns
        cost.data = cost_infill  # / 1000  # only use this / 1000 if costs are in meters

        sector_target = sector_target_matrix.get_matrix(
            current_slice.aggregate(sector_target_matrix.segmentation.naming_order)
        )

        tld = pd.read_csv(tlds[current_slice.aggregate(["p", "direction_od"]).generate_name()])
        tld["from"] = tld["trav_dist"].shift().fillna(0)
        tld.loc[tld["from"] > tld["trav_dist"], "from"] = 0
        tld["ave_dist"] = (tld["trav_dist"] + tld["from"]) / 2

        ### sectoral constraint section ###
        trans = constraint_area_trans.set_index("cumbria_local_id")[
            "cumbria_local_normits_composite_id"
        ].to_dict()
        col_sector = col.rename(trans).groupby("cumbria_local_id").sum().reset_index()
        col_sector.columns = ["model_zone_id", "trips"]
        row_sector = row.rename(trans).groupby("cumbria_local_id").sum().reset_index()
        row_sector.columns = ["model_zone_id", "trips"]
        sector_target_furnessed, _, _ = furness.furness_pandas_wrapper(
            sector_target.data, row_sector, col_sector, tol=0.001
        )
        sector_target_furnessed = (
            sector_target.data * row.sum() / sector_target.data.sum().sum()
        )
        LOG.info(
            "Difference between Trip End productions and Target Sector Matrix productions: %s",
            row.sum() - sector_target_furnessed.sum(axis=1).sum(),
        )
        LOG.info(
            "Difference between Trip End attractions and Target Sector Matrix attractions: %s",
            col.sum() - sector_target_furnessed.sum(axis=0).sum(),
        )

        LOG.info("Running Gravity Model: %s, for slice %s.", name, current_slice)

        cost_function = cost_functions.BuiltInCostFunction.LOG_NORMAL.get_cost_function()

        cost_distributions = gravity_model.MultiCostDistribution.from_pandas(
            tld=tld,
            cat_zone_correspondence=tld_zones,
            func_params={
                i: cost_function.default_params for i in tld_zones["tld_area"].unique()
            },
            tld_cat_col=";index",
            tld_min_col="from",
            tld_max_col="trav_dist",
            tld_avg_col="ave_dist",
            tld_trips_col="trips",
            lookup_cat_col="tld_area",
            lookup_zone_col="cumbria_local_id",
        )

        calib_gm = gravity_model.MultiAreaGravityModelCalibrator(
            row,
            col,
            cost.data,
            cost_function,
        )

        inputs.append(
            (
                current_slice,
                cost_distributions,
                constraint_area_trans,
                sector_target_furnessed,
                calib_gm,
                out_dir,
                tld_zones["cumbria_local_id"],  # change id
                run_gm,
                run_adjust,
                adj_target_options,
            )
        )

    multiprocess(seg_furness, arg_list=inputs, process_count=0 if not run_gm else max_process)


def _use_as_list(input_list: int | list[int]) -> list[int]:
    """
    Function to ensure that input is always returned as a list,
    even if a single integer is provided. This is because the subsets
    parameter in SegmentationInput requires a dictionary with list values.

    Parameters
    ----------
    input_list : int or list of int
        The input value(s) to be converted to a list.

    Returns
    -------
    list of int
        The input value(s) as a list.
    """
    return input_list if isinstance(input_list, list) else [input_list]


def main(cfg: DistributeConf):
    """
    Main function to execute the 4D constraint gravity model with post ME furness adjustment.
    All inputs are defined in the distribute_config.yml file and loaded into the DistributeConf dataclass.
    """
    log_path = pathlib.Path(cfg.output_path).parent / f"{cfg.gm_run_name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    LOG.setLevel(logging.INFO)
    LOG.addHandler(file_handler)

    # Save config file contents to the LOG for reference
    LOG.info(
        "Distribution config file contents: ===================================================================\n%s\n===================================================================\n",
        cfg.to_yaml(),
    )

    # To improve memory efficiency, each tp is processed separately.
    # This ensures the loaded DVectors aren't too large but multiprocessing will still work
    for tp_subset in cfg.timeperiod_subset:

        # --- Segment subsets -------------------------------------------------------
        m_subset = cfg.mode_subset
        p_subset = cfg.purpose_subset
        direction_od_subset = cfg.direction_subset
        direction_od_list = _use_as_list(direction_od_subset)

        # --- Adjustment target options ---------------------------------------------
        # YAML stores each target as {apply: bool, max_cap: int}; convert to (bool, int) tuples
        adj_target_options = {
            k: (v["apply"], v["max_cap"]) for k, v in cfg.adj_target_options.items()
        }

        # --- Lookups and zoning systems --------------------------------------------
        tld_lookup = pd.read_csv(cfg.tld_lookup_path)
        zoning = cb.ZoningSystem.get_zoning(cfg.zone_system)
        sector = cb.ZoningSystem.get_zoning(cfg.sector_system)

        z2s_cfg = cfg.zone_to_sector_lookup
        local_composite_sector = pd.read_csv(z2s_cfg["path"])
        local_composite_sector.columns = z2s_cfg["columns"]
        local_composite_sector["cumbria_local_normits_composite_id"] = local_composite_sector[
            "cumbria_local_normits_composite_id"
        ].replace(sector.name_to_id)

        if cfg.internal_only:
            # filter on cumbria_local_id being between 1000000 and 2000000 (2... and 3... are buffer and external zones)
            tld_lookup = tld_lookup[
                (tld_lookup["cumbria_local_id"] >= 1000000)
                & (tld_lookup["cumbria_local_id"] < 2000000)
            ]
            zoning = zoning.to_internal()

        # --- Split p into HB and NHB -----------------------------------------------
        hb_p_subset = (
            [p for p in p_subset if p in list(range(1, 9))]
            if isinstance(p_subset, list)
            else (p_subset if p_subset in list(range(1, 9)) else None)
        )
        nhb_p_subset = (
            [p for p in p_subset if p in list(range(11, 19))]
            if isinstance(p_subset, list)
            else (p_subset if p_subset in list(range(11, 19)) else None)
        )

        # --- Adjustment target matrix segmentation and MatrixFiles -----------------
        adj_target_cfg = cfg.adj_target_matrices
        full_seg_p = cb.Segmentation(
            cb.SegmentationInput(
                enum_segments=adj_target_cfg["naming_order"],
                naming_order=adj_target_cfg["naming_order"],
                subsets={
                    "m": _use_as_list(m_subset),
                    "p": _use_as_list(p_subset),
                    "tp": _use_as_list(tp_subset),
                    "direction_od": _use_as_list(direction_od_subset),
                },
            )
        )
        adj_target_purpose = MatrixFiles(
            full_seg_p,
            sector,
            MatrixType.OD,
            pathlib.Path(adj_target_cfg["folder_path"]),
            filename_template=adj_target_cfg["filename_template"],
        )

        # --- Cost files ------------------------------------------------------------
        cost_cfg = cfg.cost_files
        cost_seg = cb.Segmentation(
            cb.SegmentationInput(
                enum_segments=cost_cfg["naming_order"],
                naming_order=cost_cfg["naming_order"],
                subsets={"m": _use_as_list(m_subset)},
            )
        )
        costs = MatrixFiles(
            cost_seg,
            zoning,
            MatrixType.OD,
            pathlib.Path(cost_cfg["folder_path"]),
            filename_template=cost_cfg["filename_template"],
        )

        # --- TLD files -------------------------------------------------------------
        tld_cfg = cfg.tld_files
        tld_seg = cb.Segmentation(
            cb.SegmentationInput(
                enum_segments=tld_cfg["naming_order"],
                naming_order=tld_cfg["naming_order"],
                subsets={
                    "p": _use_as_list(p_subset),
                    "direction_od": _use_as_list(direction_od_subset),
                },
            )
        )
        tlds = {}
        tld_dir = pathlib.Path(tld_cfg["folder_path"])
        tld_template = tld_cfg["filename_template"]
        for tld_slice in tld_seg.iter_slices():
            tld_name = tld_slice.generate_name()
            file_name = tld_name.replace("fr", "hb_fr").replace("to", "hb_to")
            tlds[tld_name] = tld_dir / tld_template.format(slice_name=file_name)

        # --- Trip ends -------------------------------------------------------------
        te_cfg = cfg.trip_ends
        dvec_map = {}
        if 0 in direction_od_list:
            prod_nhb = cb.DVector.load(te_cfg["prod_nhb"])
            attr_nhb = cb.DVector.load(te_cfg["attr_nhb"])
            if cfg.internal_only:
                # Filter on internal zones, and keep only one zoning system in order to balance trip ends
                prod_nhb = cb.DVector(
                    segmentation=prod_nhb.segmentation,
                    import_data=prod_nhb.data,
                    zoning_system=zoning,
                )
                prod_nhb = prod_nhb.to_internal(zone_name=zoning.name)
                attr_nhb = cb.DVector(
                    segmentation=attr_nhb.segmentation,
                    import_data=attr_nhb.data,
                    zoning_system=zoning,
                )
                attr_nhb = attr_nhb.to_internal(zone_name=zoning.name).balance_by_segments(
                    prod_nhb
                )
            prod_nhb = (
                prod_nhb.aggregate(["p", "m", "tp"])
                .filter_segment_value("p", nhb_p_subset, keep_filtered=True)
                .filter_segment_value("m", m_subset, keep_filtered=True)
                .filter_segment_value("tp", tp_subset, keep_filtered=True)
                .aggregate_comp_zones(zoning)
            )
            attr_nhb = (
                attr_nhb.aggregate(["p", "m", "tp"])
                .filter_segment_value("p", nhb_p_subset, keep_filtered=True)
                .filter_segment_value("m", m_subset, keep_filtered=True)
                .filter_segment_value("tp", tp_subset, keep_filtered=True)
                .aggregate_comp_zones(zoning)
            )
            dvec_map[0] = (prod_nhb, attr_nhb)
        if 1 in direction_od_list:
            hb_prod_fr = cb.DVector.load(te_cfg["hb_prod_fr"])
            hb_attr_fr = cb.DVector.load(te_cfg["hb_attr_fr"])
            if cfg.internal_only:
                # Filter on internal zones, and keep only one zoning system in order to balance trip ends
                hb_prod_fr = cb.DVector(
                    segmentation=hb_prod_fr.segmentation,
                    import_data=hb_prod_fr.data,
                    zoning_system=zoning,
                )
                hb_prod_fr = hb_prod_fr.to_internal(zone_name=zoning.name)
                hb_attr_fr = cb.DVector(
                    segmentation=hb_attr_fr.segmentation,
                    import_data=hb_attr_fr.data,
                    zoning_system=zoning,
                )
                hb_attr_fr = hb_attr_fr.to_internal(zone_name=zoning.name).balance_by_segments(
                    hb_prod_fr
                )
            hb_prod_fr = (
                hb_prod_fr.aggregate(["p", "m", "tp"])
                .filter_segment_value("p", hb_p_subset, keep_filtered=True)
                .filter_segment_value("m", m_subset, keep_filtered=True)
                .filter_segment_value("tp", tp_subset, keep_filtered=True)
                .aggregate_comp_zones(zoning)
            )
            hb_attr_fr = (
                hb_attr_fr.aggregate(["p", "m", "tp"])
                .filter_segment_value("p", hb_p_subset, keep_filtered=True)
                .filter_segment_value("m", m_subset, keep_filtered=True)
                .filter_segment_value("tp", tp_subset, keep_filtered=True)
                .aggregate_comp_zones(zoning)
            )
            dvec_map[1] = (hb_prod_fr, hb_attr_fr)
        if 2 in direction_od_list:
            hb_prod_to = cb.DVector.load(te_cfg["hb_prod_to"])
            hb_attr_to = cb.DVector.load(te_cfg["hb_attr_to"])
            if cfg.internal_only:
                # Filter on internal zones, and keep only one zoning system in order to balance trip ends
                hb_prod_to = cb.DVector(
                    segmentation=hb_prod_to.segmentation,
                    import_data=hb_prod_to.data,
                    zoning_system=zoning,
                )
                hb_prod_to = hb_prod_to.to_internal(zone_name=zoning.name)
                hb_attr_to = cb.DVector(
                    segmentation=hb_attr_to.segmentation,
                    import_data=hb_attr_to.data,
                    zoning_system=zoning,
                )
                hb_attr_to = hb_attr_to.to_internal(zone_name=zoning.name).balance_by_segments(
                    hb_prod_to
                )
            hb_prod_to = (
                hb_prod_to.aggregate(["p", "m", "tp"])
                .filter_segment_value("p", hb_p_subset, keep_filtered=True)
                .filter_segment_value("m", m_subset, keep_filtered=True)
                .filter_segment_value("tp", tp_subset, keep_filtered=True)
                .aggregate_comp_zones(zoning)
            )
            hb_attr_to = (
                hb_attr_to.aggregate(["p", "m", "tp"])
                .filter_segment_value("p", hb_p_subset, keep_filtered=True)
                .filter_segment_value("m", m_subset, keep_filtered=True)
                .filter_segment_value("tp", tp_subset, keep_filtered=True)
                .aggregate_comp_zones(zoning)
            )
            dvec_map[2] = (hb_prod_to, hb_attr_to)

        prod = pd.concat({k: v[0].data for k, v in dvec_map.items()})
        attr = pd.concat({k: v[1].data for k, v in dvec_map.items()})
        prod.index.names = [
            "direction_od",
            "p",
            "m",
            "tp",
        ]  # enum segments + naming order. Subsets is m-1, no p, tp, 1,2,3,4
        full_seg_p = cb.Segmentation(
            cb.SegmentationInput(
                enum_segments=prod.index.names,
                naming_order=prod.index.names,
                subsets={
                    "m": _use_as_list(m_subset),
                    "p": _use_as_list(p_subset),
                    "tp": _use_as_list(tp_subset),
                    "direction_od": _use_as_list(direction_od_subset),
                },
            )
        )
        prod = cb.DVector(import_data=prod, segmentation=full_seg_p, zoning_system=zoning)
        attr.index.names = ["direction_od", "p", "m", "tp"]
        attr = cb.DVector(import_data=attr, segmentation=full_seg_p, zoning_system=zoning)

        # --- Run -------------------------------------------------------------------
        run_opts = cfg.run_options
        _4d_constraint_gravity_model(
            row_trip_ends=prod,
            col_trip_ends=attr,
            name=cfg.gm_run_name,
            tlds=tlds,
            tld_zones=tld_lookup,
            cost_matrix=costs,
            constraint_area_trans=local_composite_sector,
            sector_target_matrix=adj_target_purpose,
            out_dir=pathlib.Path(cfg.output_path),
            run_gm=run_opts["run_gm"],
            run_adjust=run_opts["run_adjust"],
            adj_target_options=adj_target_options,
            max_process=cfg.max_process,
        )


if __name__ == "__main__":

    distribute_config = DistributeConf.load_yaml(
        pathlib.Path(__file__).parent / "distribute_config_car_with_sectoral_constraint.yml"
    )

    main(distribute_config)
