"""Where the Fluvius data comes from and how its files map to household types."""

from __future__ import annotations

from dataclasses import dataclass

DATASET_ID = "1_50-verbruiksprofielen-dm-elek-kwartierwaarden-voor-een-volledig-jaar"
DATASET_PAGE = f"https://opendata.fluvius.be/explore/dataset/{DATASET_ID}/"
ATTACHMENT_URL = (
    "https://opendata.fluvius.be/api/explore/v2.1/catalog/datasets/"
    + DATASET_ID
    + "/attachments/{attachment_id}"
)

QUARTERS_PER_DAY = 96


@dataclass(frozen=True)
class RawFile:
    """A file published as attachment of the dataset."""

    attachment_id: str
    filename: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return ATTACHMENT_URL.format(attachment_id=self.attachment_id)


# Sizes and checksums of the files as downloaded on 4 December 2026
# (dataset last modified by Fluvius on 10 November 2026).
RAW_FILES = (
    RawFile(
        "p6269_1_50_dmk_sample_elek_2024_deel_1_zip",
        "P6269_1_50_DMK_Sample_Elek_2024_Deel_1.zip",
        197_375_122,
        "0f8addd57bd9f7bc0fd0c28b019a4b6c8753a19e3fd301de758f5a5858c9d86c",
    ),
    RawFile(
        "p6269_1_50_dmk_sample_elek_2024_deel_2_zip",
        "P6269_1_50_DMK_Sample_Elek_2024_Deel_2.zip",
        199_377_167,
        "cfef37973c40e503fe53afa4966bbdcd7a12525fb8b20881f365d0ee8616a3d6",
    ),
    RawFile(
        "1_50_aanleveirng_dmk_elek_fluvius_legende_25200929_xlsx",
        "legende.xlsx",
        20_436,
        "344ac3a69adab39bb0e6cdf490b63380ea5ebb0c83cc26ab964c73430c1b0acf",
    ),
)


@dataclass(frozen=True)
class HouseholdType:
    """One of the eight household categories in the dataset (300 meters each)."""

    key: str
    csv_name: str
    solar: bool
    heat_pump: bool
    ev: bool

    @property
    def label(self) -> str:
        parts = []
        if self.heat_pump:
            parts.append("heat pump")
        if self.ev:
            parts.append("EV")
        parts.append("solar" if self.solar else "no solar")
        return ", ".join(parts)


# ZP = zonnepanelen (solar panels), WP = warmtepomp (heat pump), EV = electric vehicle.
HOUSEHOLD_TYPES = (
    HouseholdType("base", "P6269_Open_Data_geen_ZP.csv", solar=False, heat_pump=False, ev=False),
    HouseholdType("pv", "P6269_Open_Data_enkel_ZP.csv", solar=True, heat_pump=False, ev=False),
    HouseholdType("hp", "P6269_Open_Data_WP_geen_ZP.csv", solar=False, heat_pump=True, ev=False),
    HouseholdType("hp_pv", "P6269_Open_Data_WP_met_ZP.csv", solar=True, heat_pump=True, ev=False),
    HouseholdType("ev", "P6269_Open_Data_EV_geen_ZP.csv", solar=False, heat_pump=False, ev=True),
    HouseholdType("ev_pv", "P6269_Open_Data_EV_met_ZP.csv", solar=True, heat_pump=False, ev=True),
    HouseholdType(
        "hp_ev", "P6269_Open_Data_WP_EV_geen_ZP.csv", solar=False, heat_pump=True, ev=True
    ),
    HouseholdType(
        "hp_ev_pv", "P6269_Open_Data_WP_EV_met_ZP.csv", solar=True, heat_pump=True, ev=True
    ),
)

TYPE_BY_KEY = {t.key: t for t in HOUSEHOLD_TYPES}
HOUSEHOLDS_PER_TYPE = 300
