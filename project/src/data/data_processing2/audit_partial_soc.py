"""Audit partial-SOC SNL cells without modifying the production datasets.

Place alongside extract_m1a.py, extract_hg2.py and process_hg2.py.
Candidate flags are diagnostic heuristics, not final inclusion criteria.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "m1a"))
sys.path.insert(0, str(ROOT / "hg2"))

import extract_m1a as m1a
import extract_hg2 as hg2
from process_hg2 import discover_pairs




def curve_stats(time, voltage, nominal_ah):
    time, voltage = np.asarray(time), np.asarray(voltage)
    if (len(time) < 2 or not np.isfinite(time).all()
            or not np.isfinite(voltage).all() or np.any(np.diff(time) <= 0)):
        return {}
    duration = float(time[-1] - time[0])
    return dict(n_points=len(time), duration_s=duration,
                v_start=float(voltage[0]), v_end=float(voltage[-1]),
                v_min=float(voltage.min()), v_max=float(voltage.max()),
                cc_capacity_Ah=0.5 * nominal_ah * duration / 3600)


def m1a_cells(root):
    for path in sorted(root.glob("SNL_18650_LFP_*.csv")):
        protocol = m1a.parse_protocol(path)
        if protocol["soc_window"] == "0-100":
            continue
        cell = str(pd.read_csv(path, nrows=1, usecols=["cell_id"]).iloc[0, 0])
        summary = m1a.read_query26_summary(root / "query26_summary_all_cells.csv", cell)
        raw = pd.read_csv(path, usecols=["cycle", "cycle_time", "v", "row"])
        records = []
        for cycle, group in raw.groupby("cycle", sort=False):
            if cycle not in summary.index:
                continue
            group = group.sort_values(["cycle_time", "row"])
            t, v = group.cycle_time.to_numpy(float), group.v.to_numpy(float)
            if not curve_stats(t, v, m1a.Q_NOM_AH):
                continue
            t, v, _ = m1a.trim_terminal_voltage_hold(t, v)
            stats = curve_stats(t, v, m1a.Q_NOM_AH)
            if stats:
                records.append(dict(cycle_index=int(cycle), **stats))
        yield cell, protocol, summary, records, m1a.Q_NOM_AH, 3.6


def hg2_cells(root):
    for cell, cycle_path, ts_path in discover_pairs(root):
        protocol = hg2.parse_protocol(cycle_path)
        if protocol["soc_window"] == "0-100" or not np.isclose(protocol["charge_c_rate"], 0.5):
            continue
        try:
            summary = hg2.read_cycle_summary(cycle_path)
        except ValueError as exc:
            print(f"Skipping {cell}: {exc}")
            continue
        ts = hg2.read_timeseries(ts_path)
        summary, _ = hg2.attach_timeseries_efc(summary, ts)
        records = []
        for cycle, group in ts.groupby("cycle_index", sort=False):
            if cycle not in summary.index:
                continue
            try:
                curve = hg2.extract_charge_curve_from_timeseries(group, ts_path, cycle, 0.5)
            except ValueError:
                continue
            stats = curve_stats(curve.time_s, curve.voltage_V, hg2.Q_NOM_AH)
            if stats:
                records.append(dict(cycle_index=int(cycle), **stats))
        yield cell, protocol, summary, records, hg2.Q_NOM_AH, 4.2


def audit(chemistry, cell, protocol, summary, records, q_nom, cutoff):
    # All cycle-summary rows are kept, even when voltage extraction failed.
    cols = ["efc_start", "efc_end", "ah_c", "ah_d"]
    cols += [c for c in ("min_current_A", "max_current_A") if c in summary]
    result = summary[cols].reset_index(names="cycle_index").sort_values("efc_end")
    stats = pd.DataFrame(records, columns=[
        "cycle_index", "n_points", "duration_s", "v_start", "v_end",
        "v_min", "v_max", "cc_capacity_Ah"])
    result = result.merge(stats, on="cycle_index", how="left", validate="one_to_one")
    initial = result.iloc[:3].dropna(subset=["cc_capacity_Ah"])
    # The longest initial charge is a provisional full-range reference.
    ref = initial.loc[initial.cc_capacity_Ah.idxmax()] if len(initial) else None
    reference_valid = bool(ref is not None
                           and ref.cc_capacity_Ah >= 0.6 * q_nom
                           and ref.v_end >= cutoff - 0.05)
    result["possible_full_charge"] = False
    if reference_valid:
        result["possible_full_charge"] = (
            (result.cc_capacity_Ah >= 0.8 * ref.cc_capacity_Ah)
            & (result.v_end >= cutoff - 0.05)
            & (result.v_start <= ref.v_start + 0.15)
        )
    candidates = result[result.possible_full_charge]
    lower = candidates[candidates.efc_end < 50].tail(1)
    upper = candidates[candidates.efc_end >= 50].head(1)
    # Inspect the values rather than using this flag as a lifetime estimator:
    # composite diagnostic cycles can contain multiple charge/discharge legs.
    result["discharge_capacity_fraction"] = result.ah_d / q_nom
    result["cell_id"], result["chemistry"] = cell, chemistry
    result["soc_window"] = protocol["soc_window"]
    result["discharge_c_rate"] = protocol["discharge_c_rate"]
    report = dict(cell_id=cell, chemistry=chemistry, soc_window=protocol["soc_window"],
                  discharge_c_rate=protocol["discharge_c_rate"],
                  initial_reference_cycle=int(ref.cycle_index) if ref is not None else np.nan,
                  initial_reference_Ah=ref.cc_capacity_Ah if ref is not None else np.nan,
                  reference_valid=reference_valid,
                  candidate_count=len(candidates),
                  lower_cycle=lower.cycle_index.iloc[0] if len(lower) else np.nan,
                  lower_efc=lower.efc_end.iloc[0] if len(lower) else np.nan,
                  upper_cycle=upper.cycle_index.iloc[0] if len(upper) else np.nan,
                  upper_efc=upper.efc_end.iloc[0] if len(upper) else np.nan)
    return report, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m1a-root", type=Path, default=Path("/work3/claho/battery_datasets/sandia_snl"))
    parser.add_argument("--hg2-root", type=Path, default=Path("/work3/claho/SNL NMC"))
    parser.add_argument("--chemistry", choices=["M1A", "HG2", "both"], default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("project/models/report/partial_soc_audit"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for chemistry, factory, root in (("M1A", m1a_cells, args.m1a_root),
                                      ("HG2", hg2_cells, args.hg2_root)):
        if args.chemistry not in (chemistry, "both"):
            continue
        if not root.is_dir():
            raise FileNotFoundError(root)
        for cell, protocol, summary, records, q_nom, cutoff in factory(root):
            report, detail = audit(chemistry, cell, protocol, summary, records, q_nom, cutoff)
            reports.append(report)
            detail.to_csv(args.output_dir / f"{chemistry}_{len(reports):03d}_cycles.csv", index=False)
            print(f"{cell}: possible full-charge bracket {report['lower_efc']:.2f} .. "
                  f"{report['upper_efc']:.2f} EFC", flush=True)
    if not reports:
        raise RuntimeError("No matching partial-SOC cells found.")
    pd.DataFrame(reports).to_csv(args.output_dir / "partial_soc_summary.csv", index=False)
    print(f"Saved audit for {len(reports)} cells in {args.output_dir}")


if __name__ == "__main__":
    main()
