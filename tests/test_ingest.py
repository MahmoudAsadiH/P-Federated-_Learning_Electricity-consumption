import zipfile

import pandas as pd
import pytest

from fedload.data.ingest import DataError, find_member, read_type
from fedload.data.sources import HOUSEHOLD_TYPES, TYPE_BY_KEY

HEADER = (
    "EAN_ID,Datum,Datum_Startuur,Volume_Afname_KWh,Volume_Injectie_KWh,"
    "Warmtepomp_Indicator,Elektrisch_Voertuig_Indicator,PV_Installatie_Indicator,"
    "Contract_Categorie"
)


def write_archive(folder, csv_name, rows):
    path = folder / "part.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(csv_name, "\n".join([HEADER, *rows]) + "\n")
    return path


def hp_pv_rows(flags="1,0,1", contract="Residentieel"):
    return [
        f"601,2024-01-01,2024-01-01T00:00:00.000Z,0.15400000,0E-8,{flags},{contract}",
        f"601,2024-01-01,2024-01-01T00:15:00.000Z,0.16500000,0.02000000,{flags},{contract}",
        f"602,2024-01-01,2024-01-01T00:00:00.000Z,0.04300000,0E-8,{flags},{contract}",
        f"602,2024-01-01,2024-01-01T00:15:00.000Z,0E-8,0.31000000,{flags},{contract}",
    ]


def test_eight_types_cover_all_flag_combinations():
    combos = {(t.solar, t.heat_pump, t.ev) for t in HOUSEHOLD_TYPES}
    assert len(HOUSEHOLD_TYPES) == 8 and len(combos) == 8


def test_read_type_returns_typed_columns(tmp_path):
    htype = TYPE_BY_KEY["hp_pv"]
    write_archive(tmp_path, htype.csv_name, hp_pv_rows())
    table = read_type(tmp_path, htype, expect_households=2).to_pandas()
    assert list(table.columns) == ["household_id", "local_time", "offtake_kwh", "injection_kwh"]
    assert table["household_id"].tolist() == [601, 601, 602, 602]
    # the stamp is kept as local wall-clock time, the trailing Z is ignored
    assert table["local_time"].iloc[1] == pd.Timestamp("2024-01-01 00:15")
    assert table["local_time"].dt.tz is None
    assert table["offtake_kwh"].tolist() == pytest.approx([0.154, 0.165, 0.043, 0.0])
    assert table["injection_kwh"].tolist() == pytest.approx([0.0, 0.02, 0.0, 0.31])


def test_flags_must_match_the_household_type(tmp_path):
    htype = TYPE_BY_KEY["hp_pv"]
    write_archive(tmp_path, htype.csv_name, hp_pv_rows(flags="1,0,0"))
    with pytest.raises(DataError, match="PV_Installatie_Indicator"):
        read_type(tmp_path, htype, expect_households=2)


def test_only_residential_contracts(tmp_path):
    htype = TYPE_BY_KEY["hp_pv"]
    write_archive(tmp_path, htype.csv_name, hp_pv_rows(contract="Professioneel"))
    with pytest.raises(DataError, match="contract"):
        read_type(tmp_path, htype, expect_households=2)


def test_negative_volume_is_rejected(tmp_path):
    htype = TYPE_BY_KEY["hp_pv"]
    rows = hp_pv_rows()
    rows[0] = rows[0].replace("0.15400000", "-0.15400000")
    write_archive(tmp_path, htype.csv_name, rows)
    with pytest.raises(DataError, match="negative"):
        read_type(tmp_path, htype, expect_households=2)


def test_time_stamps_in_another_format_are_rejected(tmp_path):
    htype = TYPE_BY_KEY["hp_pv"]
    rows = hp_pv_rows()
    rows[1] = rows[1].replace("00:15:00.000Z", "00:15:00+01:00")
    write_archive(tmp_path, htype.csv_name, rows)
    with pytest.raises(DataError, match="time stamps"):
        read_type(tmp_path, htype, expect_households=2)


def test_number_of_meters_is_checked(tmp_path):
    htype = TYPE_BY_KEY["hp_pv"]
    write_archive(tmp_path, htype.csv_name, hp_pv_rows())
    with pytest.raises(DataError, match="expected 300"):
        read_type(tmp_path, htype)


def test_missing_csv(tmp_path):
    write_archive(tmp_path, "something_else.csv", hp_pv_rows())
    with pytest.raises(FileNotFoundError):
        find_member(tmp_path, TYPE_BY_KEY["base"].csv_name)
