"""
find_failure_cases.py — pulls the N worst-PSNR sequences per variant from
each runs/<out_dir>/<variant>/per_sequence_results.csv, and writes:

  1. failure_cases_per_variant.csv  -- worst N rows per variant, one file
  2. failure_cases_summary.csv      -- all variants combined, sorted by PSNR,
                                        so you can see which sequences are
                                        globally hardest across every variant
  3. printed console report

Usage:
  python find_failure_cases.py --runs-dir runs/full_ranus --top-n 5

  # or point it at specific CSVs directly if your layout differs:
  python find_failure_cases.py --csv runs/full_ranus/full/per_sequence_results.csv \
                                --csv runs/full_ranus/no_gate/per_sequence_results.csv \
                                --top-n 5

Column names are auto-detected (case-insensitive substring match), since the
exact fieldnames in per_sequence_records depend on MetricAccumulator's
internals. If PSNR can't be found automatically, pass --psnr-col explicitly.
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path


def find_column(fieldnames: list[str], candidates: list[str]) -> str | None:
    """Case-insensitive substring match against candidate names, in priority order."""
    lower_map = {f.lower(): f for f in fieldnames}
    for cand in candidates:
        for lower_name, orig_name in lower_map.items():
            if cand in lower_name:
                return orig_name
    return None


def load_variant_csv(csv_path: Path, psnr_col_override: str | None) -> tuple[str, list[dict]]:
    """Returns (variant_name, rows) where rows have a normalized '_PSNR_FLOAT' key added."""
    variant_name = csv_path.parent.name  # e.g. runs/full_ranus/no_gate/per_sequence_results.csv -> "no_gate"

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    if not rows:
        print(f"[warn] {csv_path} has no rows, skipping.")
        return variant_name, []

    psnr_col = psnr_col_override or find_column(fieldnames, ["psnr"])
    if psnr_col is None:
        print(f"[warn] Could not find a PSNR column in {csv_path}. "
              f"Available columns: {fieldnames}. Skipping this file.")
        return variant_name, []

    seq_col = find_column(fieldnames, ["sequence_id", "sequence", "seq_id", "seq"])
    weather_col = find_column(fieldnames, ["weather"])
    scene_col = find_column(fieldnames, ["scene"])

    clean_rows = []
    for r in rows:
        try:
            psnr_val = float(r[psnr_col])
        except (ValueError, TypeError):
            continue  # skip rows with missing/non-numeric PSNR
        clean_rows.append({
            "variant": variant_name,
            "sequence": r.get(seq_col, "") if seq_col else "",
            "weather": r.get(weather_col, "") if weather_col else "",
            "scene": r.get(scene_col, "") if scene_col else "",
            "PSNR": psnr_val,
            "_source_csv": str(csv_path),
            "_raw_row": r,
        })

    return variant_name, clean_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=None,
                     help="Parent dir containing <variant>/per_sequence_results.csv subfolders, "
                          "e.g. runs/full_ranus")
    ap.add_argument("--csv", action="append", default=None,
                     help="Explicit path(s) to per_sequence_results.csv. Can be repeated. "
                          "Overrides --runs-dir if given.")
    ap.add_argument("--top-n", type=int, default=5, help="How many worst-PSNR sequences per variant")
    ap.add_argument("--psnr-col", default=None, help="Force a specific PSNR column name if auto-detect fails")
    ap.add_argument("--out-dir", default="failure_case_reports")
    args = ap.parse_args()

    if args.csv:
        csv_paths = [Path(p) for p in args.csv]
    elif args.runs_dir:
        csv_paths = sorted(Path(p) for p in glob.glob(f"{args.runs_dir}/*/per_sequence_results.csv"))
    else:
        ap.error("Provide either --runs-dir or one or more --csv paths.")

    if not csv_paths:
        print("[error] No per_sequence_results.csv files found.")
        return

    print(f"Found {len(csv_paths)} per-sequence CSVs:")
    for p in csv_paths:
        print(f"  {p}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    per_variant_worst = {}

    for csv_path in csv_paths:
        variant_name, rows = load_variant_csv(csv_path, args.psnr_col)
        if not rows:
            continue
        rows_sorted = sorted(rows, key=lambda r: r["PSNR"])  # ascending: worst first
        worst_n = rows_sorted[: args.top_n]
        per_variant_worst[variant_name] = worst_n
        all_rows.extend(rows)

    if not all_rows:
        print("[error] No usable rows found across any CSV (PSNR column not detected?). "
              "Try passing --psnr-col explicitly.")
        return

    # ---- Report 1: worst-N per variant, grouped ----
    per_variant_csv = out_dir / "failure_cases_per_variant.csv"
    fieldnames = ["variant", "rank_within_variant", "sequence", "weather", "scene", "PSNR", "source_csv"]
    with open(per_variant_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for variant_name, worst_n in per_variant_worst.items():
            for rank, r in enumerate(worst_n, start=1):
                writer.writerow({
                    "variant": variant_name,
                    "rank_within_variant": rank,
                    "sequence": r["sequence"],
                    "weather": r["weather"],
                    "scene": r["scene"],
                    "PSNR": round(r["PSNR"], 4),
                    "source_csv": r["_source_csv"],
                })
    print(f"\nWrote per-variant worst-{args.top_n} report: {per_variant_csv}")

    # ---- Report 2: all rows combined, globally sorted ----
    all_sorted = sorted(all_rows, key=lambda r: r["PSNR"])
    summary_csv = out_dir / "failure_cases_summary.csv"
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "sequence", "weather", "scene", "PSNR", "source_csv"])
        writer.writeheader()
        for r in all_sorted:
            writer.writerow({
                "variant": r["variant"],
                "sequence": r["sequence"],
                "weather": r["weather"],
                "scene": r["scene"],
                "PSNR": round(r["PSNR"], 4),
                "source_csv": r["_source_csv"],
            })
    print(f"Wrote globally-sorted summary: {summary_csv}")

    # ---- Console report ----
    print(f"\n{'=' * 70}\nWorst {args.top_n} sequences per variant (by PSNR)\n{'=' * 70}")
    for variant_name, worst_n in per_variant_worst.items():
        print(f"\n[{variant_name}]")
        for rank, r in enumerate(worst_n, start=1):
            weather_str = f" | {r['weather']}" if r["weather"] else ""
            scene_str = f" | {r['scene']}" if r["scene"] else ""
            print(f"  {rank}. {r['sequence']}{weather_str}{scene_str}  PSNR={r['PSNR']:.3f}")

    # ---- Sequences that are hard across MULTIPLE variants (most useful finding) ----
    seq_counts: dict[str, list[str]] = {}
    for variant_name, worst_n in per_variant_worst.items():
        for r in worst_n:
            seq_counts.setdefault(r["sequence"], []).append(variant_name)

    recurring = {seq: variants for seq, variants in seq_counts.items() if len(variants) > 1}
    if recurring:
        print(f"\n{'=' * 70}\nSequences that are a top-{args.top_n} failure for MULTIPLE variants\n"
              f"(strong candidates for your failure-case writeup)\n{'=' * 70}")
        for seq, variants in sorted(recurring.items(), key=lambda kv: -len(kv[1])):
            print(f"  {seq}: fails badly in {len(variants)} variants -> {variants}")
    else:
        print("\nNo sequence appeared in the worst-N list for more than one variant.")

    print(f"\nDone. Full CSVs written to: {out_dir}/")


if __name__ == "__main__":
    main()
