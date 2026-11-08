"""Print the schema (columns, types, row counts) of every raw Parquet file."""
from pathlib import Path
import duckdb

RAW = Path("data/raw")

lines = []
for file in sorted(RAW.glob("*.parquet")):
    path = file.as_posix()
    size_gb = file.stat().st_size / 1e9
    n_rows = duckdb.sql(f"SELECT COUNT(*) FROM '{path}'").fetchall()[0][0]
    columns = duckdb.sql(f"DESCRIBE SELECT * FROM '{path}'").fetchall()

    lines.append(f"=== {file.name}: {size_gb:.2f} GB, {n_rows:,} rows, {len(columns)} columns")
    for name, dtype, *_ in columns:
        lines.append(f"  {name}: {dtype}")
    lines.append("")

report = "\n".join(lines)
print(report)
Path("reports/schema.txt").write_text(report, encoding="utf-8")