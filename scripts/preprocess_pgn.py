#!/usr/bin/env python3
"""Preprocess PGN files into numpy training arrays.

Usage:
    python scripts/preprocess_pgn.py --input data/raw/games.pgn --output data/processed --min-rating 2000
    python scripts/preprocess_pgn.py --input data/raw/games.pgn.zst --output data/processed --max-games 100000
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.pgn_parser import process_pgn_to_arrays


def main():
    parser = argparse.ArgumentParser(description="Preprocess PGN to numpy arrays")
    parser.add_argument("--input", required=True, help="Path to PGN or PGN.zst file")
    parser.add_argument("--output", default="data/processed", help="Output directory")
    parser.add_argument("--min-rating", type=int, default=2000, help="Minimum player rating")
    parser.add_argument("--chunk-size", type=int, default=1_000_000, help="Positions per chunk file")
    parser.add_argument("--max-games", type=int, default=None, help="Maximum games to process")
    parser.add_argument("--num-workers", type=int, default=None, help="Parallel workers (default: auto)")
    parser.add_argument("--batch-size", type=int, default=200, help="Games per worker batch (default: 200)")
    parser.add_argument("--min-disk-gb", type=float, default=5.0, help="Stop if free disk below this (GB)")
    args = parser.parse_args()

    print(f"Processing: {args.input}")
    print(f"Output: {args.output}")
    print(f"Min rating: {args.min_rating}")
    if args.max_games:
        print(f"Max games: {args.max_games}")

    total = process_pgn_to_arrays(
        pgn_path=args.input,
        output_dir=args.output,
        min_rating=args.min_rating,
        chunk_size=args.chunk_size,
        max_games=args.max_games,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        min_disk_gb=args.min_disk_gb,
    )
    print(f"\nDone! Processed {total:,} positions.")


if __name__ == "__main__":
    main()
