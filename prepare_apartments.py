"""Извлекает для лабораторных структурированные поля из файла UCI версии 10K."""
import argparse
from pathlib import Path

import pandas as pd

from experiments import APARTMENT_CATEGORY, APARTMENT_NUMERIC, RENT, ROOT


def prepare(source: Path):
    columns = [*APARTMENT_NUMERIC, *APARTMENT_CATEGORY, "cityname", RENT]
    frame = pd.read_csv(source, sep=";", encoding="cp1252",
                        usecols=[*columns, "currency", "price_type", "amenities"])
    if len(frame) != 10_000:
        raise ValueError("Ожидается исходный файл UCI версии 10K с 10 000 строками.")
    monthly = frame.loc[frame["currency"].eq("USD") & frame["price_type"].eq("Monthly")]
    result = monthly.loc[:, columns].copy()
    result["amenities_count"] = monthly["amenities"].str.split(",").str.len().fillna(0).astype(int)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="CSV из архива apartments_for_rent_classified_10K.7z")
    records = prepare(parser.parse_args().source)
    records.to_csv(ROOT / "data" / "apartments_10k.csv", index=False)
    print(f"Сохранено {len(records):,} объявлений о помесячной аренде в USD.")
