# Raw Dataset Provenance

- **File:** `data/raw/titanic.csv`
- **Upstream source:** `https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv`
- **Raw download URL:** `https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv`
- **Retrieved on:** 2026-12-31
- **File size:** 57,018 bytes
- **Line count:** 892 lines (1 header row + 891 passenger records)
- **SHA-256:** `81787D320D7F7B03DF935E91DE8BD19E11D45C5BBCAB86EF4D4A76DC91B7D4F2`

## Columns (15)

`survived`, `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked`,
`class`, `who`, `adult_male`, `deck`, `embark_town`, `alive`, `alone`

## Schema Notes and Limitations

This file is the curated training-subset table redistributed via the
`mwaskom/seaborn-data` repository (historically derived from the Kaggle/OpenML
Titanic passenger manifest of 891 rows). It omits personal identifiers such as
passenger name, ticket number, and raw cabin identifier; only the cabin deck
letter (`deck`) is retained.

Because identifying fields are omitted, distinct passengers who share identical
recorded attributes (for example, adult males paying the same third-class fare
without recorded age or deck) appear as exact duplicate rows in this table.
Duplicate rows are therefore audited and reported rather than automatically
dropped.

## Integrity Policy

`data/raw/titanic.csv` is treated as immutable input. Feature engineering and
derived outputs are written to `data/processed/`.
