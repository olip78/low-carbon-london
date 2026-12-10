"""Rebuild the half-hour panel from the official ZIP and the household coverage audit."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq


STEP_NS = 1_800_000_000_000
STEP_S = 1800
PROGRAM_START = int(np.datetime64("2013-01-01T00:00:00", "s").astype(int)) // STEP_S
PROGRAM_END = int(np.datetime64("2014-01-01T00:00:00", "s").astype(int)) // STEP_S


def load_observed(project):
    with (project / "output/eda/coverage.csv").open() as source:
        homes = list(csv.DictReader(source))
    ids = pa.array([h["LCLid"] for h in homes])
    def slot(value):
        return int(np.datetime64(value, "s").astype(int)) // STEP_S
    first = np.array([slot(h["first"]) if h["first"] else 0 for h in homes])
    lengths = np.array([slot(h["last"]) - start + 1 if h["last"] else 0
                        for h, start in zip(homes, first)])
    offsets = np.r_[0, np.cumsum(lengths)]
    values = np.full(offsets[-1], np.nan)
    archive = project / "data/raw/LCL-FullData.zip"
    energy = "KWH/hh (per half hour) "
    options = arrow_csv.ConvertOptions(column_types={"DateTime": pa.timestamp("ns"), energy: pa.float64()},
                                       null_values=["Null", ""])
    total = 0
    with subprocess.Popen(["unzip", "-p", str(archive), "CC_LCL-FullData.csv"], stdout=subprocess.PIPE) as proc:
        reader = arrow_csv.open_csv(proc.stdout, read_options=arrow_csv.ReadOptions(block_size=8 << 20),
                                    convert_options=options)
        for batch in reader:
            total += batch.num_rows
            present = batch.filter(pc.is_valid(batch[energy]))
            indices = pc.index_in(present["LCLid"], value_set=ids)
            assert indices.null_count == 0
            idx = indices.to_numpy()
            ns = present["DateTime"].to_numpy().view("int64")
            assert (ns % STEP_NS == 0).all()
            relative = ns // STEP_NS - first[idx]
            assert ((relative >= 0) & (relative < lengths[idx])).all()
            # The source audit confirmed duplicate keys have identical numeric values.
            values[offsets[idx] + relative] = present[energy].to_numpy()
        if proc.wait() != 0:
            raise RuntimeError("Cannot decompress the meter archive")
    assert total == sum(int(h["rows"]) for h in homes)
    return homes, first, offsets, values


def write_panel(project, output, max_gap):
    homes, first, offsets, values = load_observed(project)
    output.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("LCLid", pa.string()), ("stdorToU", pa.string()), ("DateTime", pa.timestamp("ms")),
                        ("kwh", pa.float64()), ("status", pa.string())])
    with pq.ParquetWriter(output / "readings.parquet", schema, compression="zstd",
                          use_dictionary=["LCLid", "stdorToU", "status"]) as writer, (
            output / "interpolation-by-household.csv").open("w") as stream:
        stats = csv.writer(stream)
        stats.writerow(["LCLid", "group", "observed", "interpolated", "missing", "single_gap_slots",
                        "double_gap_slots", "long_gap_slots", "boundary_short_slots", "max_gap_slots",
                        "interpolated_2013", "estimated_kwh_2013"])
        for i, h in enumerate(homes):
            y = values[offsets[i]:offsets[i + 1]]
            mask = np.isnan(y)
            assert mask.sum() == int(h["absent_within_span"])
            transitions = np.diff(np.r_[False, mask, False].astype("int8"))
            starts, ends = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
            sizes = ends - starts
            status = np.zeros(len(y), dtype="int8")
            status[mask] = 2
            boundary_slots = 0
            for start, end in zip(starts[sizes <= max_gap], ends[sizes <= max_gap]):
                assert start > 0 and end < len(y)
                if any(first[i] + start - 1 < b <= first[i] + end for b in (PROGRAM_START, PROGRAM_END)):
                    boundary_slots += end - start
                    continue
                y[start:end] = np.linspace(y[start - 1], y[end], end - start + 2)[1:-1]
                status[start:end] = 1
            slots = np.arange(first[i], first[i] + len(y))
            inside = (status == 1) & (slots >= PROGRAM_START) & (slots < PROGRAM_END)
            stats.writerow([h["LCLid"], h["group"], (status == 0).sum(), (status == 1).sum(),
                            (status == 2).sum(), (sizes == 1).sum(), 2 * (sizes == 2).sum(),
                            sizes[sizes > max_gap].sum(), boundary_slots, sizes.max(initial=0),
                            inside.sum(), y[inside].sum()])
            if len(y):
                table = pa.Table.from_arrays([
                    pa.repeat(h["LCLid"], len(y)), pa.repeat(h["group"], len(y)),
                    pa.array((slots * STEP_S * 1000).astype("datetime64[ms]")),
                    pa.array(y, mask=status == 2),
                    pc.take(pa.array(["observed", "interpolated", "missing"]), pa.array(status))], schema=schema)
                writer.write_table(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-gap", type=int, default=2, choices=[1, 2])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        panel = Path(tmp) / "panel"
        write_panel(args.project, panel, args.max_gap)
        panel.rename(args.output)
