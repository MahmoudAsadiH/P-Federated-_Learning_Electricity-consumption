"""Read the raw Fluvius CSV files (inside the zip archives) into typed tables.

Each archive holds four CSV files, one per household type, with one row per
meter and quarter-hour::

    EAN_ID,Datum,Datum_Startuur,Volume_Afname_KWh,Volume_Injectie_KWh,
    Warmtepomp_Indicator,Elektrisch_Voertuig_Indicator,PV_Installatie_Indicator,
    Contract_Categorie

``Datum_Startuur`` looks like UTC (``2024-01-01T00:00:00.000Z``) but holds the
local wall-clock time in Belgium: on 31 March the hour 02:00-03:00 is missing and
on 27 October it occurs twice. The stamp is therefore read as a naive local time.
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from fedload.data.sources import HOUSEHOLD_TYPES, HOUSEHOLDS_PER_TYPE, HouseholdType

log = logging.getLogger(__name__)

RAW_COLUMN_TYPES = {
    "EAN_ID": pa.int32(),
    "Datum": pa.string(),
    "Datum_Startuur": pa.string(),
    "Volume_Afname_KWh": pa.float64(),
    "Volume_Injectie_KWh": pa.float64(),
    "Warmtepomp_Indicator": pa.int8(),
    "Elektrisch_Voertuig_Indicator": pa.int8(),
    "PV_Installatie_Indicator": pa.int8(),
    "Contract_Categorie": pa.string(),
}


class DataError(ValueError):
    """The data does not look like what the pipeline expects."""


def find_member(raw_dir: Path, csv_name: str) -> tuple[Path, str]:
    """Locate a CSV file in one of the zip archives in ``raw_dir``."""
    for archive in sorted(raw_dir.glob("*.zip")):
        with zipfile.ZipFile(archive) as zf:
            for member in zf.namelist():
                if Path(member).name == csv_name:
                    return archive, member
    raise FileNotFoundError(f"{csv_name} not found in any archive in {raw_dir}")


def _only_value(table: pa.Table, column: str):
    values = pc.unique(table[column]).to_pylist()
    if len(values) != 1:
        raise DataError(f"{column}: expected one value, found {values}")
    return values[0]


def check_raw_table(table: pa.Table, htype: HouseholdType, expect_households: int | None) -> None:
    """Fail when the file content contradicts the household type it belongs to."""
    for column in ("EAN_ID", "Datum_Startuur", "Volume_Afname_KWh", "Volume_Injectie_KWh"):
        if table[column].null_count:
            raise DataError(f"{htype.csv_name}: missing values in {column}")
    for column in ("Volume_Afname_KWh", "Volume_Injectie_KWh"):
        if pc.min(table[column]).as_py() < 0:
            raise DataError(f"{htype.csv_name}: negative values in {column}")
    flags = {
        "Warmtepomp_Indicator": htype.heat_pump,
        "Elektrisch_Voertuig_Indicator": htype.ev,
        "PV_Installatie_Indicator": htype.solar,
    }
    for column, expected in flags.items():
        if _only_value(table, column) != int(expected):
            raise DataError(f"{htype.csv_name}: {column} does not match type '{htype.key}'")
    if _only_value(table, "Contract_Categorie") != "Residentieel":
        raise DataError(f"{htype.csv_name}: non-residential contract category")
    n_households = pc.count_distinct(table["EAN_ID"]).as_py()
    if expect_households is not None and n_households != expect_households:
        raise DataError(f"{htype.csv_name}: {n_households} meters, expected {expect_households}")


def read_type(
    raw_dir: Path, htype: HouseholdType, expect_households: int | None = HOUSEHOLDS_PER_TYPE
) -> pa.Table:
    """Read the CSV of one household type.

    Returns the columns ``household_id``, ``local_time`` (naive, seconds),
    ``offtake_kwh`` and ``injection_kwh`` in the row order of the file.
    """
    archive, member = find_member(raw_dir, htype.csv_name)
    with zipfile.ZipFile(archive) as zf, zf.open(member) as fh:
        table = pacsv.read_csv(
            pa.PythonFile(fh, mode="r"),
            read_options=pacsv.ReadOptions(block_size=64 << 20),
            convert_options=pacsv.ConvertOptions(column_types=RAW_COLUMN_TYPES),
        )
    check_raw_table(table, htype, expect_households)
    endings = pc.unique(pc.utf8_slice_codeunits(table["Datum_Startuur"], 19)).to_pylist()
    if endings != [".000Z"]:
        raise DataError(f"{htype.csv_name}: time stamps do not end in .000Z but in {endings[:5]}")
    # "2024-01-01T00:00:00.000Z" -> naive local timestamp (the Z is not meaningful)
    stamps = pc.strptime(
        pc.utf8_slice_codeunits(table["Datum_Startuur"], 0, 19),
        format="%Y-%m-%dT%H:%M:%S",
        unit="s",
    )
    return pa.table(
        {
            "household_id": pc.cast(table["EAN_ID"], pa.int16()),
            "local_time": stamps,
            "offtake_kwh": pc.cast(table["Volume_Afname_KWh"], pa.float32()),
            "injection_kwh": pc.cast(table["Volume_Injectie_KWh"], pa.float32()),
        }
    )


def ingest(raw_dir: Path, out_dir: Path, overwrite: bool = False) -> list[Path]:
    """Write one parquet file per household type to ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for htype in HOUSEHOLD_TYPES:
        target = out_dir / f"{htype.key}.parquet"
        if target.exists() and not overwrite:
            log.info("%s exists, skipping", target.name)
        else:
            table = read_type(raw_dir, htype)
            pq.write_table(table, target, compression="zstd")
            log.info("%s: %d rows", target.name, table.num_rows)
        written.append(target)
    return written
