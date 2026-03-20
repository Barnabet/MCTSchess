#!/usr/bin/env python3
"""Download Lichess monthly datasets, filter 2000+ ELO games, and build training data.

Downloads one month at a time (starting from most recent), processes it into
chunked numpy arrays, then deletes the raw PGN to conserve disk space.

Usage:
    python scripts/download_and_process_lichess.py --output data/processed --min-rating 2000
    python scripts/download_and_process_lichess.py --start-year 2024 --start-month 12 --stop-year 2020
    python scripts/download_and_process_lichess.py --months 24   # Process last 24 months
"""

import argparse
import os
import sys
import subprocess
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.pgn_parser import process_pgn_to_arrays

LICHESS_BASE_URL = "https://database.lichess.org/standard"
RAW_DIR = "data/raw"


def get_month_url(year: int, month: int) -> str:
    return f"{LICHESS_BASE_URL}/lichess_db_standard_rated_{year:04d}-{month:02d}.pgn.zst"


def get_month_filename(year: int, month: int) -> str:
    return f"lichess_db_standard_rated_{year:04d}-{month:02d}.pgn.zst"


def iter_months_descending(start_year: int, start_month: int, stop_year: int, stop_month: int):
    """Yield (year, month) tuples from start down to stop (inclusive)."""
    y, m = start_year, start_month
    while (y, m) >= (stop_year, stop_month):
        yield y, m
        m -= 1
        if m < 1:
            m = 12
            y -= 1


def download_file(url: str, dest: str) -> bool:
    """Download a file using a single curl stream.

    Simple and reliable — no HEAD requests, no range splitting.
    Lichess per-connection speed is what it is.
    """
    print(f"\n{'='*70}")
    print(f"Downloading: {os.path.basename(dest)}")
    print(f"Destination: {dest}")
    print(f"{'='*70}")

    dest_dir = os.path.dirname(dest) or "."
    os.makedirs(dest_dir, exist_ok=True)

    result = subprocess.run(
        [
            "curl", "-L", "-C", "-",
            "--retry", "10", "--retry-delay", "30", "--retry-max-time", "3600",
            "-o", dest,
            "--progress-bar",
            url,
        ],
        capture_output=False,
    )

    if result.returncode != 0:
        print(f"WARNING: Download failed (return code {result.returncode})")
        if os.path.exists(dest):
            os.remove(dest)
        return False

    if not os.path.exists(dest) or os.path.getsize(dest) < 1000:
        print(f"WARNING: File too small or missing")
        if os.path.exists(dest):
            os.remove(dest)
        return False

    size_gb = os.path.getsize(dest) / (1024**3)
    print(f"Downloaded: {size_gb:.2f} GB")
    return True


def get_disk_free_gb(path: str = "/workspace") -> float:
    stat = shutil.disk_usage(path)
    return stat.free / (1024**3)


def count_existing_positions(output_dir: str) -> int:
    """Count total positions across all existing chunk files."""
    import numpy as np
    out = Path(output_dir)
    total = 0
    for f in sorted(out.glob("boards_*.npy")):
        arr = np.load(str(f), mmap_mode="r")
        total += len(arr)
    return total


def main():
    parser = argparse.ArgumentParser(
        description="Download and process Lichess data into training arrays"
    )
    parser.add_argument("--output", default="data/processed",
                        help="Output directory for numpy chunks")
    parser.add_argument("--min-rating", type=int, default=2000,
                        help="Minimum ELO rating for both players (default: 2000)")
    parser.add_argument("--chunk-size", type=int, default=1_000_000,
                        help="Positions per chunk file (default: 1M)")
    parser.add_argument("--start-year", type=int, default=None,
                        help="Year to start from (default: current year)")
    parser.add_argument("--start-month", type=int, default=None,
                        help="Month to start from (default: previous month)")
    parser.add_argument("--stop-year", type=int, default=2013,
                        help="Year to stop at (default: 2013)")
    parser.add_argument("--stop-month", type=int, default=1,
                        help="Month to stop at (default: 1)")
    parser.add_argument("--months", type=int, default=None,
                        help="Number of months to process (overrides stop-year/month)")
    parser.add_argument("--max-games-per-month", type=int, default=None,
                        help="Max games to process per month (useful for testing)")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Number of parallel workers (default: auto)")
    parser.add_argument("--min-disk-gb", type=float, default=15.0,
                        help="Stop if free disk drops below this (GB)")
    parser.add_argument("--raw-dir", default=RAW_DIR,
                        help="Temp directory for downloaded PGNs")
    parser.add_argument("--keep-raw", action="store_true",
                        help="Don't delete raw PGN files after processing")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print what would be downloaded without doing it")

    args = parser.parse_args()

    # Determine start month (default: 2 months ago, since current month is incomplete
    # and previous month may not be published yet)
    now = datetime.now()
    if args.start_year is None or args.start_month is None:
        # Go back 2 months to be safe
        two_months_ago = now.replace(day=1) - timedelta(days=62)
        start_year = args.start_year or two_months_ago.year
        start_month = args.start_month or two_months_ago.month
    else:
        start_year = args.start_year
        start_month = args.start_month

    # Determine stop point
    if args.months:
        # Calculate stop from start - months
        y, m = start_year, start_month
        for _ in range(args.months - 1):
            m -= 1
            if m < 1:
                m = 12
                y -= 1
        stop_year, stop_month = y, m
    else:
        stop_year = args.stop_year
        stop_month = args.stop_month

    print(f"Lichess Data Pipeline")
    print(f"=====================")
    print(f"Processing: {start_year}-{start_month:02d} -> {stop_year}-{stop_month:02d}")
    print(f"Min rating: {args.min_rating}")
    print(f"Output: {args.output}")
    print(f"Chunk size: {args.chunk_size:,}")
    if args.max_games_per_month:
        print(f"Max games/month: {args.max_games_per_month:,}")
    print(f"Min free disk: {args.min_disk_gb:.1f} GB")
    print()

    # Check existing data
    existing = count_existing_positions(args.output)
    if existing > 0:
        print(f"Existing processed positions: {existing:,}")
        print(f"New data will be appended (chunk indices auto-continued)")
        print()

    if args.dry_run:
        print("DRY RUN - would download:")
        for year, month in iter_months_descending(start_year, start_month, stop_year, stop_month):
            url = get_month_url(year, month)
            print(f"  {url}")
        return

    # Process months
    months_processed = 0
    total_positions = existing

    for year, month in iter_months_descending(start_year, start_month, stop_year, stop_month):
        # Check disk space
        free_gb = get_disk_free_gb()
        if free_gb < args.min_disk_gb:
            print(f"\nStopping: only {free_gb:.1f} GB free (minimum: {args.min_disk_gb:.1f} GB)")
            break

        filename = get_month_filename(year, month)
        raw_path = os.path.join(args.raw_dir, filename)

        # Download
        if os.path.exists(raw_path) and os.path.getsize(raw_path) > 1000:
            print(f"\nUsing existing download: {raw_path}")
        else:
            url = get_month_url(year, month)
            success = download_file(url, raw_path)
            if not success:
                print(f"Skipping {year}-{month:02d} (download failed)")
                continue

        # Process
        print(f"\nProcessing {year}-{month:02d}...")
        print(f"  Filtering games with both players >= {args.min_rating} ELO")

        try:
            positions = process_pgn_to_arrays(
                pgn_path=raw_path,
                output_dir=args.output,
                min_rating=args.min_rating,
                chunk_size=args.chunk_size,
                max_games=args.max_games_per_month,
                num_workers=args.num_workers,
                min_disk_gb=args.min_disk_gb,
            )
            total_positions += positions
            months_processed += 1
            print(f"  Extracted {positions:,} positions from {year}-{month:02d}")
            print(f"  Total positions so far: {total_positions:,}")
        except Exception as e:
            print(f"  ERROR processing {year}-{month:02d}: {e}")
            import traceback
            traceback.print_exc()

        # Clean up raw file
        if not args.keep_raw and os.path.exists(raw_path):
            size_gb = os.path.getsize(raw_path) / (1024**3)
            os.remove(raw_path)
            print(f"  Deleted raw file ({size_gb:.2f} GB freed)")

    # Summary
    print(f"\n{'='*70}")
    print(f"PIPELINE COMPLETE")
    print(f"{'='*70}")
    print(f"Months processed: {months_processed}")
    print(f"Total positions: {total_positions:,}")
    print(f"Output directory: {args.output}")

    # List output files
    out = Path(args.output)
    chunks = sorted(out.glob("boards_*.npy"))
    if chunks:
        print(f"Chunk files: {len(chunks)}")
        print(f"  First: {chunks[0].name}")
        print(f"  Last:  {chunks[-1].name}")

    free_gb = get_disk_free_gb()
    print(f"Free disk space: {free_gb:.1f} GB")


if __name__ == "__main__":
    main()
