"""Audit LG-MJ1/ELT extraction without modifying the shared processing code.

Usage:
    python test_lg_mj1_processing.py
    python test_lg_mj1_processing.py processed --early early.parquet \
        --late late.parquet --metadata metadata.parquet
    python test_lg_mj1_processing.py standardized cell63.parquet cell66.parquet
    python test_lg_mj1_processing.py standardized cell63.parquet \
        --pipeline-order --shared-module cell_processing

Processed mode supports the user's shared wide snapshot format and the partner's
long curve format. Current and capacity cannot be checked from voltage-only
snapshots; standardized mode checks them against the exact selected raw rows.
"""
from pathlib import Path
import argparse
import importlib

import numpy as np
import pandas as pd

DATA_DIR = Path("/work3/s214728/battery-predictions/processed_data/lg_mj1")
Q_NOM_AH = 3.5
SOH_THRESHOLD = 0.90
MIN_DURATION_H = 0.45
MAX_DURATION_H = 1.60
MAX_DT_S = 300.0
CURVE_TYPES = {"efc0", "efc50_lower", "efc50_upper"}


def read_table(path):
    path = Path(path).expanduser()
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def trapz(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


class Audit:
    def __init__(self):
        self.problems = []
        self.warnings = []
        self.curves = 0
        self.cells = set()
        self.rpts = 0

    def problem(self, cell, msg):
        self.problems.append((str(cell), msg))

    def warn(self, cell, msg):
        self.warnings.append((str(cell), msg))

    def finish(self):
        print("\n========== SUMMARY ==========")
        print(f"Cells inspected:     {len(self.cells)}")
        print(f"Curves inspected:    {self.curves}")
        print(f"RPT rows inspected:  {self.rpts}")
        print(f"Flagged problems:    {len(self.problems)}")
        print(f"Warnings:            {len(self.warnings)}")
        for label, entries in (("PROBLEMS", self.problems), ("WARNINGS", self.warnings)):
            if entries:
                print(f"\n{label}:")
                for cell, msg in entries:
                    print(f"  {cell}: {msg}")
        return 1 if self.problems else 0


def require_columns(frame, cols, label):
    missing = set(cols) - set(frame.columns)
    if missing:
        raise ValueError(f"{label}: missing required columns {sorted(missing)}")


def audit_curve(a, cell, name, t, v, *, current=None, discharge_sign=-1,
                nominal=Q_NOM_AH, capacity_expected=None):
    """Check time, voltage and (if available) physical discharge quantities."""
    a.curves += 1
    a.cells.add(str(cell))
    issues = []
    t, v = np.asarray(t, float), np.asarray(v, float)
    if len(t) != len(v) or len(t) < 10:
        a.problem(cell, f"{name}: fewer than 10 samples or unequal time/voltage lengths")
        return
    if not (np.isfinite(t).all() and np.isfinite(v).all()):
        a.problem(cell, f"{name}: non-finite time or voltage")
        return
    dt = np.diff(t)
    duration = (t[-1] - t[0]) / 3600.0
    if not np.isclose(t[0], 0, atol=1e-6, rtol=0):
        issues.append(f"time starts at {t[0]:.6g} s rather than zero")
    if np.any(dt <= 0):
        issues.append("non-increasing timestamps")
    if np.max(dt) > MAX_DT_S:
        issues.append(f"maximum time gap {np.max(dt):.1f} s > {MAX_DT_S:g} s")
    if not MIN_DURATION_H <= duration <= MAX_DURATION_H:
        issues.append(f"duration {duration:.3f} h outside {MIN_DURATION_H:.2f}–{MAX_DURATION_H:.2f} h")
    elif not 0.65 <= duration <= 1.30:
        a.warn(cell, f"{name}: physically allowed but unusual duration {duration:.3f} h")
    if v[0] < 3.95:
        issues.append(f"low starting voltage {v[0]:.3f} V")
    if v[-1] > 2.70:
        issues.append(f"high ending voltage {v[-1]:.3f} V")
    if (v <= 1.0).any():
        issues.append("invalid voltage <= 1 V")

    q = median = None
    if current is not None:
        i = np.asarray(current, float) * discharge_sign
        if len(i) != len(t) or not np.isfinite(i).all():
            issues.append("non-finite current or unequal current/time lengths")
        else:
            median = float(np.median(i))
            if (i <= 0).any():
                issues.append("current sign is inconsistent with discharge")
            if not 0.70 <= median / nominal <= 1.30:
                issues.append(f"median current {median:.3f} A outside 0.7–1.3C")
            if np.all(dt > 0):
                q = trapz(i, t) / 3600
                if not 2.20 <= q <= 4.20:
                    issues.append(f"integrated capacity {q:.3f} Ah outside 2.20–4.20 Ah")
                if capacity_expected is not None:
                    if not np.isclose(q, capacity_expected, atol=1e-6, rtol=0.01):
                        issues.append(f"integrated Q={q:.3f} Ah differs from summary Q={capacity_expected:.3f} Ah")
    status = "CHECK" if issues else "OK"
    i_text = f"I={median:.3f}A" if median is not None else "I=n/a"
    q_text = f"Q={q:.3f}Ah" if q is not None else "Q=n/a"
    print(f"{str(cell):24s} {name:16s} N={len(t):6d} "
          f"T={duration:6.3f}h V={v[0]:.3f}->{v[-1]:.3f} "
          f"dt_max={np.max(dt):7.2f}s {i_text} {q_text} {status}")
    if issues:
        a.problem(cell, name + ": " + "; ".join(issues))


def recompute_lifetime(efc, capacity, total_efc=None):
    """Match the replacement module's 90%-SOH rule (confirm=1)."""
    soh = capacity / capacity[0]
    crossing = np.flatnonzero(soh <= SOH_THRESHOLD)
    if not len(crossing):
        return float(efc[-1] if total_efc is None else total_efc), True
    j = int(crossing[0])
    if j == 0:
        return float(efc[0]), False
    return float(efc[j-1] + (SOH_THRESHOLD-soh[j-1]) /
                 (soh[j]-soh[j-1]) * (efc[j]-efc[j-1])), False


def audit_rpts(a, cell, caps, *, nominal=Q_NOM_AH, life=None,
               censored=None, total_efc=None, reference=None):
    """Verify a check-up summary. Return sorted rows for curve comparisons."""
    efc_col = "efc" if "efc" in caps else "rpt_efc"
    require_columns(caps, [efc_col, "capacity_Ah"], "RPT summary")
    caps = caps.sort_values(efc_col, kind="stable").reset_index(drop=True)
    a.rpts += len(caps)
    if caps.empty:
        a.problem(cell, "No RPT summary rows")
        return caps
    e = caps[efc_col].to_numpy(float)
    q = caps["capacity_Ah"].to_numpy(float)
    if not np.isfinite(e).all() or not np.isfinite(q).all() or (q <= 0).any():
        a.problem(cell, "Invalid RPT EFC or capacity")
        return caps
    if np.any(np.diff(e) <= 0):
        a.problem(cell, "Non-increasing RPT EFC positions")
    if np.any((q < 2.20) | (q > 4.20)):
        a.problem(cell, "RPT summary contains capacity outside 2.20–4.20 Ah")

    if reference is not None and not np.isclose(reference, q[0]):
        a.problem(cell, "Stored RPT baseline differs from first selected capacity")
    if "soh" in caps and not np.allclose(caps["soh"], q / q[0], atol=1e-8):
        a.problem(cell, "SOH differs from selected capacity / first capacity")

    for col, low, high in [
        ("duration_h", MIN_DURATION_H, MAX_DURATION_H),
        ("median_current_A", 0.70 * nominal, 1.30 * nominal),
    ]:
        if col in caps and not caps[col].between(low, high).all():
            a.problem(cell, f"RPT summary {col} outside screening limits")
    for col, threshold, low in [
        ("voltage_start_V", 3.95, True),
        ("voltage_end_V", 2.70, False),
    ]:
        if col in caps:
            valid = caps[col].ge(threshold) if low else caps[col].le(threshold)
            if not valid.all():
                a.problem(cell, f"RPT summary {col} fails voltage criterion")

    count_col = next((c for c in ("n_runs", "n_1c_candidates", "n_full_1c_discharges")
                      if c in caps), None)
    if count_col:
        counts = caps[count_col]
        if (counts <= 0).any():
            a.problem(cell, "Check-up with no detected discharge")
        if (counts != 2).any():
            a.warn(cell, f"{int((counts != 2).sum())} RPT(s) do not have exactly two candidates")
        if (counts == 1).any():
            a.warn(cell, f"{int((counts == 1).sum())} RPT(s) use a single detected cycle")
        if "selected_candidate_position" in caps:
            expected = np.where(counts >= 2, 2, 1)
            if not np.array_equal(caps["selected_candidate_position"].to_numpy(), expected):
                a.problem(cell, "Selected cycle differs from second-standard-cycle rule")

    if "counter_capacity_Ah" in caps:
        counter = caps["counter_capacity_Ah"].to_numpy(float)
        valid = np.isfinite(counter)
        if valid.any():
            err = np.abs(counter[valid] - q[valid]) / q[valid]
            if np.max(err) > 0.20:
                a.problem(cell, f"Counter/integrated Q differ by {np.max(err):.1%}")
            elif np.max(err) > 0.05:
                a.warn(cell, f"Counter/integrated Q differ by up to {np.max(err):.1%}")
        if not valid.all():
            a.warn(cell, "Some RPT counter capacities unavailable")

    if total_efc is not None and (not np.isfinite(total_efc) or total_efc < e[-1] - 1e-6):
        a.problem(cell, "Total observed EFC is invalid or precedes the final RPT")
    expected_life, expected_censored = recompute_lifetime(e, q, total_efc)
    if censored is not None and bool(censored) != expected_censored:
        a.problem(cell, "Stored censoring disagrees with RPT summary")
    if life is not None:
        if expected_censored and total_efc is None:
            # Final RPT EFC is only a lower bound; shared module uses whole-file EFC.
            if not np.isfinite(life) or life + 1e-6 < expected_life:
                a.problem(cell, "Censored lifetime precedes final RPT EFC")
            else:
                a.warn(cell, "Censored lifetime cannot be exactly recomputed without total observed EFC")
        elif not np.isclose(life, expected_life, atol=1e-5, rtol=1e-8):
            a.problem(cell, f"Stored lifetime {life:.4f} != recomputed {expected_life:.4f}")
    print(f"{cell}: RPTs={len(caps)}, Q_initial={q[0]:.3f} Ah, "
          f"SOH_last={q[-1]/q[0]:.3f}, "
          f"life {'>=' if expected_censored else '='} {expected_life:.2f} EFC")
    return caps


def paired_samples(a, cell, name, frame, time_col, voltage_col):
    """Trim padding from unequal-length late curves, never hide interior NaNs."""
    require_columns(frame, [time_col, voltage_col], name)
    pair = frame[[time_col, voltage_col]]
    absent = pair.isna().all(axis=1).to_numpy()
    present = np.flatnonzero(~absent)
    if not len(present):
        a.problem(cell, f"{name}: no curve samples")
        return None
    trimmed = pair.iloc[:int(present[-1])+1]
    if trimmed.isna().any().any():
        a.problem(cell, f"{name}: missing or mismatched time/voltage within curve")
        return None
    return trimmed[time_col].to_numpy(float), trimmed[voltage_col].to_numpy(float)


def audit_snapshots(a, cell, early, late):
    """Check unmodified process_cell's returned early and late DataFrames."""
    if early is None or early.empty:
        a.warn(cell, "Early RPT snapshot not available")
    else:
        pair = paired_samples(a, cell, "early", early, "time_s", "early_curve")
        if pair is not None:
            audit_curve(a, cell, "early", *pair)
    if late is None or late.empty:
        a.warn(cell, "Late RPT snapshot not available / target not bracketed")
    else:
        for location in ("lower", "upper"):
            name = f"late_{location}"
            pair = paired_samples(a, cell, name, late, f"{location}_curve_time", f"{location}_curve")
            if pair is not None:
                audit_curve(a, cell, name, *pair)
        require_columns(late, ["weight"], "late snapshot")
        weights = late["weight"].to_numpy(float)
        if not np.isfinite(weights).all() or not np.allclose(weights, weights[0]) or not 0 <= weights[0] <= 1:
            a.problem(cell, "Invalid late interpolation weight")
        else:
            print(f"{cell}: late upper-curve interpolation weight={weights[0]:.6f}")


def get_callable(spec):
    module_name, function_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)


def standardized(args, a):
    """Exercise the actual replacement module on standardized cell frames."""
    from lg_mj1_processing import lgmj1_cycle_life_from_df

    shared = importlib.import_module(args.shared_module) if args.shared_module else None
    if args.pipeline_order or shared:
        from config_and_cleaning import calculate_efc

    loader = get_callable(args.loader) if args.loader else read_table
    paths = []
    for item in args.input:
        path = Path(item).expanduser()
        paths.extend(sorted(p for p in path.iterdir() if p.suffix.lower() in {".csv", ".parquet"}) if path.is_dir() else [path])
    if not paths:
        raise ValueError("No standardized data files found")

    for path in paths:
        try:
            frame = loader(path)
            if not isinstance(frame, pd.DataFrame):
                raise TypeError("Loader must return one standardized DataFrame")
            require_columns(frame, ["time_s", "voltage_V", "current_A", "discharge_capacity_Ah"], str(path))
            groups = frame.groupby("cell_id", sort=False) if "cell_id" in frame else [(path.stem, frame)]
            for cell, df in groups:
                a.cells.add(str(cell))
                try:
                    if args.pipeline_order or shared:
                        df = calculate_efc(df.copy(), args.nominal, cell_id="elt")
                        df = df.sort_values("EFC", kind="stable").reset_index(drop=True)
                    else:
                        df = df.reset_index(drop=True)
                    result = lgmj1_cycle_life_from_df(df, args.nominal, pick="max",
                                                     discharge_sign=-1)
                    caps = audit_rpts(
                        a, cell, result["caps"], nominal=args.nominal,
                        life=result["cycle_life"], censored=result["censored"],
                        total_efc=result["total_efc"], reference=result["reference_Ah"])
                    print(f"  Time diagnostics: {result['time_diagnostics']}")
                    for row in caps.itertuples(index=False):
                        start, end = int(row.discharge_start_idx), int(row.discharge_end_idx)
                        if not 0 <= start < end < len(df):
                            a.problem(cell, f"RPT{row.rpt_id}: invalid positional boundaries {start}:{end}")
                            continue
                        curve = df.iloc[start:end+1]
                        t = curve["time_s"].to_numpy(float)
                        audit_curve(a, cell, f"RPT{row.rpt_id}", t-t[0],
                                    curve["voltage_V"], current=curve["current_A"],
                                    discharge_sign=-1, nominal=args.nominal,
                                    capacity_expected=row.capacity_Ah)
                        if not np.isclose((t[-1]-t[0])/3600, row.duration_h):
                            a.problem(cell, f"RPT{row.rpt_id}: raw duration differs from summary")
                    if shared:
                        # Call the exact existing shared functions, no modifications.
                        sub = shared.select_caps_for_targets(caps, args.early_target, args.late_target)
                        early, late = shared.extract_rpt_discharge_curves(
                            df, sub, efc_early=args.early_target, efc_late=args.late_target)
                        audit_snapshots(a, cell, early, late)
                except Exception as exc:
                    a.problem(cell, f"Extraction failed: {exc}")
        except Exception as exc:
            a.problem(path.name, f"Could not load standardized input: {exc}")


def optional_value(series, *names):
    for name in names:
        if name in series and pd.notna(series[name]):
            return series[name]
    return None


def processed(args, a):
    """Audit stored snapshots and any supplied metadata/RPT summary."""
    root = args.data_dir.expanduser()
    meta_path = args.metadata or root / "lg_mj1_all_metadata.parquet"
    meta = read_table(meta_path)
    require_columns(meta, ["cell_id"], "metadata")
    if meta["cell_id"].duplicated().any():
        a.problem("metadata", "Duplicate cell IDs")
    meta = meta.drop_duplicates("cell_id").set_index("cell_id")
    a.cells.update(map(str, meta.index))
    print("Metadata header:\n", meta.head())

    rpt_path = args.rpts or root / "lg_mj1_rpt_summary.parquet"
    rpts = None
    rpt_by_cell = {}
    if rpt_path.exists():
        rpts = read_table(rpt_path)
        require_columns(rpts, ["cell_id"], "RPT summary")
        for cell, group in rpts.groupby("cell_id", sort=False):
            if cell not in meta.index:
                a.problem(cell, "RPT summary cell missing from metadata")
                continue
            row = meta.loc[cell]
            rpt_by_cell[cell] = audit_rpts(
                a, cell, group, nominal=args.nominal,
                life=optional_value(row, "cycle_life_efc", "cycle_life"),
                censored=optional_value(row, "cycle_life_censored", "censored"),
                total_efc=optional_value(row, "total_efc", "total_observed_efc"),
                reference=optional_value(row, "reference_Ah", "initial_capacity_Ah"),
            )
            expected_n = optional_value(row, "n_rpts", "n_full_cycles")
            if expected_n is not None and len(group) != int(expected_n):
                a.problem(cell, "Number of RPTs differs from metadata")
        for cell in set(meta.index) - set(rpt_by_cell):
            a.warn(cell, "Missing RPT summary")
    elif args.rpts is not None:
        raise FileNotFoundError(rpt_path)
    else:
        a.warn("RPT summary", "Not supplied; selected-cycle and exact lifetime checks skipped")

    # Optional partner-style metadata, if these fields are actually stored.
    for cell, row in meta.iterrows():
        if "direction" in row and row["direction"] != "discharge":
            a.problem(cell, "Metadata direction is not discharge")
        if {"efc50_lower", "efc50_upper", "weight_upper"}.issubset(row.index):
            lo, hi, w = row[["efc50_lower", "efc50_upper", "weight_upper"]].astype(float)
            if not np.isfinite([lo, hi, w]).all() or not 0 <= w <= 1:
                a.problem(cell, "Invalid metadata EFC50 bracket or weight")
            elif lo < hi and lo <= args.late_target <= hi:
                if not np.isclose(w, (args.late_target-lo)/(hi-lo)):
                    a.problem(cell, "Incorrect EFC50 upper interpolation weight")
            elif not (np.isclose(lo, hi) and abs(lo-args.late_target)<0.5):
                a.problem(cell, "Late target not bracketed in metadata")
            if "weight_lower" in row and not np.isclose(float(row["weight_lower"])+w, 1):
                a.problem(cell, "Metadata EFC50 weights do not sum to one")

    if args.early or args.late:
        early = read_table(args.early) if args.early else None
        late = read_table(args.late) if args.late else None
        for label, frame in (("early", early), ("late", late)):
            if frame is not None:
                if "cell_id" not in frame and len(meta) == 1:
                    # Standalone output from process_cell has no cell_id.
                    frame["cell_id"] = meta.index[0]
                require_columns(frame, ["cell_id"], label)
                for cell in set(frame["cell_id"]) - set(meta.index):
                    a.problem(cell, f"{label} cell missing from metadata")
        for cell in meta.index:
            a.cells.add(str(cell))
            audit_snapshots(a, cell,
                None if early is None else early.loc[early.cell_id.eq(cell)],
                None if late is None else late.loc[late.cell_id.eq(cell)])
        print("Saved shared snapshots contain voltage/time only; current and capacity checks require standardized mode.")
    else:
        curves = read_table(args.curves or root / "lg_mj1_all_curves.parquet")
        require_columns(curves, ["cell_id", "curve_type", "time_s", "voltage_V"], "long curves")
        for cell, group in curves.groupby("cell_id", sort=False):
            a.cells.add(str(cell))
            if cell not in meta.index:
                a.problem(cell, "Curve cell missing from metadata")
                continue
            observed = set(group["curve_type"])
            if observed - CURVE_TYPES:
                a.problem(cell, f"Unexpected curve types: {sorted(observed - CURVE_TYPES)}")
            if CURVE_TYPES - observed:
                a.warn(cell, f"Missing curve types: {sorted(CURVE_TYPES - observed)}")
            for name, curve in group.groupby("curve_type", sort=False):
                expected_q = None
                if cell in rpt_by_cell and "rpt_index" in curve:
                    summary = rpt_by_cell[cell]
                    id_col = "rpt_index" if "rpt_index" in summary else "rpt_id"
                    if id_col in summary and curve["rpt_index"].nunique() == 1:
                        match = summary.loc[summary[id_col].eq(curve["rpt_index"].iloc[0])]
                        if len(match) == 1:
                            expected_q = float(match["capacity_Ah"].iloc[0])
                # Sign is configurable because partner exports positive magnitude.
                audit_curve(a, cell, name, curve["time_s"], curve["voltage_V"],
                    current=curve["current_A"] if "current_A" in curve else None,
                    nominal=args.nominal, discharge_sign=args.discharge_sign,
                    capacity_expected=expected_q)
                m = meta.loc[cell]
                idx_col = name + "_rpt_index"
                if idx_col in m and "rpt_index" in curve:
                    if curve["rpt_index"].nunique() != 1 or curve["rpt_index"].iloc[0] != m[idx_col]:
                        a.problem(cell, f"{name}: RPT index differs from metadata")
                if name in m and "rpt_efc" in curve:
                    if not np.allclose(curve["rpt_efc"], float(m[name])):
                        a.problem(cell, f"{name}: EFC differs from metadata")
        for cell in set(meta.index) - set(curves["cell_id"]):
            a.warn(cell, "No exported curves (cell may not have reached targets)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = p.add_subparsers(dest="mode")
    saved = subs.add_parser("processed", help="Audit saved curve/metadata files")
    saved.add_argument("--data-dir", type=Path, default=DATA_DIR)
    saved.add_argument("--metadata", type=Path)
    saved.add_argument("--rpts", type=Path)
    saved.add_argument("--curves", type=Path, help="Long-format curve file (alternative to --early/--late)")
    saved.add_argument("--early", type=Path, help="Shared early snapshot file")
    saved.add_argument("--late", type=Path, help="Shared late snapshot file")
    saved.add_argument("--discharge-sign", type=int, choices=[-1, 1], default=1,
                       help="Long-format current sign: +1 for partner export, -1 for raw sign")
    saved.add_argument("--nominal", type=float, default=Q_NOM_AH)
    saved.add_argument("--late-target", type=float, default=50.0)

    raw = subs.add_parser("standardized", help="Test the actual LG-MJ1 module")
    raw.add_argument("input", nargs="+", help="Standardized CSV/parquet files or directories")
    raw.add_argument("--nominal", type=float, default=Q_NOM_AH)
    raw.add_argument("--loader", help="Optional module:function accepting a Path and returning a standardized DataFrame")
    raw.add_argument("--pipeline-order", action="store_true", help="Reproduce calculate_efc + stable EFC sort")
    raw.add_argument("--shared-module", help="Module containing the unchanged select_caps_for_targets and extract_rpt_discharge_curves; implies --pipeline-order")
    raw.add_argument("--early-target", type=float, default=1)
    raw.add_argument("--late-target", type=float, default=50)

    if argv is None:
        import sys
        argv = sys.argv[1:]
    args = p.parse_args(argv or ["processed"])
    a = Audit()
    try:
        if args.nominal <= 0 or not np.isfinite(args.nominal):
            raise ValueError("Nominal Ah must be positive")
        if args.mode == "standardized":
            standardized(args, a)
        elif args.mode == "processed":
            if args.curves and (args.early or args.late):
                raise ValueError("Use either --curves or --early/--late, not both")
            processed(args, a)
        else:
            p.error("Choose processed or standardized")
    except Exception as exc:
        a.problem("audit", str(exc))
    return a.finish()


if __name__ == "__main__":
    raise SystemExit(main())
