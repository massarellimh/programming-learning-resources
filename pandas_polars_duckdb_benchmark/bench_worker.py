import json
import sys
import time
from pathlib import Path

STRATA = ["crop", "soil", "climate", "slope_class", "elevation_class", "irrigation"]
KEYS = ["project_id"] + STRATA
OUT = ["group", "project_id", "plot_id", "year", "relative_year", "ndvi"]


def run_pandas(folder, fmt):
    import pandas as pd

    def read(name, **kwargs):
        if fmt == "csv":
            return pd.read_csv(folder / f"{name}.csv")
        return pd.read_parquet(folder / f"{name}.parquet", **kwargs)

    project = read("project_plots")
    keys = project[KEYS + ["start_year"]].drop_duplicates()
    control = read("control_plots").merge(keys, on=KEYS)
    first_year = project["start_year"].min() - 10

    parts = []
    for group, plots in (("project", project), ("control", control)):
        options = {} if fmt == "csv" else {"filters": [("year", ">=", first_year)]}
        ndvi = read(f"{group}_ndvi", **options)
        df = plots[["project_id", "plot_id", "start_year"]].merge(ndvi, on="plot_id")
        df = df[df["year"] >= df["start_year"] - 10]
        df = df.assign(group=group, relative_year=df["year"] - df["start_year"])
        parts.append(df[OUT])
    return pd.concat(parts, ignore_index=True)


def run_polars(folder):
    import polars as pl

    def scan(name):
        return pl.scan_parquet(folder / f"{name}.parquet")

    project = scan("project_plots")
    keys = project.select(KEYS + ["start_year"]).unique()
    control = scan("control_plots").join(keys, on=KEYS)

    def series(group, plots):
        return (
            plots.select("project_id", "plot_id", "start_year")
            .join(scan(f"{group}_ndvi"), on="plot_id")
            .filter(pl.col("year") >= pl.col("start_year") - 10)
            .with_columns(
                group=pl.lit(group),
                relative_year=pl.col("year") - pl.col("start_year"),
            )
            .select(OUT)
        )

    query = pl.concat([series("project", project), series("control", control)])
    return query.collect(engine="streaming")


def run_duckdb(folder):
    import duckdb

    f = folder.as_posix()
    cols = ", ".join(KEYS)
    query = f"""
    WITH project AS (
        SELECT * FROM '{f}/project_plots.parquet'
    ),
    keys AS (
        SELECT DISTINCT {cols}, start_year FROM project
    ),
    control AS (
        SELECT c.project_id, c.plot_id, k.start_year
        FROM '{f}/control_plots.parquet' AS c
        JOIN keys AS k USING ({cols})
    ),
    series AS (
        SELECT 'project' AS "group", p.project_id, p.plot_id, p.start_year, n.year, n.ndvi
        FROM project AS p
        JOIN '{f}/project_ndvi.parquet' AS n USING (plot_id)
        UNION ALL
        SELECT 'control', c.project_id, c.plot_id, c.start_year, n.year, n.ndvi
        FROM control AS c
        JOIN '{f}/control_ndvi.parquet' AS n USING (plot_id)
    )
    SELECT "group", project_id, plot_id, year, year - start_year AS relative_year, ndvi
    FROM series
    WHERE year >= start_year - 10
    """
    return duckdb.sql(query).to_arrow_table()


def peak_memory_mb():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 1024**2
    if sys.platform == "linux":
        # VmHWM starts fresh in each process; ru_maxrss would inherit the notebook's peak
        status = Path("/proc/self/status").read_text()
        return int(status.split("VmHWM:")[1].split()[0]) / 1024
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


RUNNERS = {
    "pandas + CSV": lambda f: run_pandas(f, "csv"),
    "pandas + Parquet": lambda f: run_pandas(f, "parquet"),
    "Polars lazy": run_polars,
    "DuckDB": run_duckdb,
}

if __name__ == "__main__":
    name, folder = sys.argv[1], Path(sys.argv[2])
    start = time.perf_counter()
    result = RUNNERS[name](folder)
    seconds = time.perf_counter() - start
    memory = peak_memory_mb()  # read before the checks below

    import polars as pl

    if type(result).__module__.startswith("pandas"):
        result = pl.from_pandas(result)
    elif not isinstance(result, pl.DataFrame):
        result = pl.from_arrow(result)
    checks = result.select(
        pl.len().alias("rows"),
        pl.col("plot_id").sum().alias("plot_sum"),
        pl.col("relative_year").sum().alias("year_sum"),
        pl.col("ndvi").sum().alias("ndvi_sum"),
    ).row(0, named=True)
    print(json.dumps({"seconds": seconds, "peak_mb": memory, **checks}))
