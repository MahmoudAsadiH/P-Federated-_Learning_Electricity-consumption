"""Command line entry point for the data preparation steps.

fedload-data download     fetch the Fluvius archives
fedload-data ingest       convert the CSV files to parquet, one file per household type
fedload-data prepare      check and choose households, write one file per household
"""

from __future__ import annotations

import argparse
import logging

from fedload.config import DEFAULT_DATA_CONFIG, load_data_config
from fedload.data.download import download_raw
from fedload.data.ingest import ingest
from fedload.data.prepare import prepare


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fedload-data", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", default=str(DEFAULT_DATA_CONFIG), help="data configuration file"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="download the raw archives")
    download.add_argument("--skip-hash-check", action="store_true", help="accept changed files")
    download.add_argument("--force", action="store_true", help="download again")
    ingest_cmd = commands.add_parser("ingest", help="convert the raw CSV files to parquet")
    ingest_cmd.add_argument("--overwrite", action="store_true")
    commands.add_parser("prepare", help="check and choose households, write one file each")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_data_config(args.config)
    if args.command == "download":
        download_raw(config.raw_dir, check_hash=not args.skip_hash_check, force=args.force)
    elif args.command == "ingest":
        ingest(config.raw_dir, config.interim_dir / "readings", overwrite=args.overwrite)
    elif args.command == "prepare":
        overview = prepare(config)
        print(overview.groupby(["role", "type"], sort=False).size().unstack("role").to_string())


if __name__ == "__main__":
    main()
