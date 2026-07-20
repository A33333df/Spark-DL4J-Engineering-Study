#!/usr/bin/env python3
"""
Reconstructed PySpark memory-pathway micro-benchmark corresponding to
Section 5.3 of the paper.

The benchmark creates 100 logical mini-batch payloads in memory. Each
payload contains:

    64 * 224 * 224 * 3 = 9,633,792 float32 values

For the paper-aligned run, --payload-file should point to one preprocessed
CIFAR-10 mini-batch stored as exactly 38,535,168 bytes of big-endian
float32 data. If it is omitted, a synthetic payload filled with 0.5 is
used only for smoke testing.

The payload RDD is persisted and materialized before timing. Every timed
run traverses the cached payloads in Python workers, computes one checksum
per payload, and reduces the checksums. Disk reading, SparkSession startup,
payload construction, and cache materialization are excluded.

This program measures the selected representation and execution pathway.
It is not an end-to-end comparison between Spark-DL4J and Python-based
deep-learning frameworks.
"""

from __future__ import annotations

import argparse
from array import array
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import List, Optional

from pyspark import StorageLevel, __version__ as pyspark_version
from pyspark.sql import SparkSession

MINI_BATCH_SIZE = 64
HEIGHT = 224
WIDTH = 224
CHANNELS = 3
FLOATS_PER_PAYLOAD = MINI_BATCH_SIZE * HEIGHT * WIDTH * CHANNELS
BYTES_PER_PAYLOAD = FLOATS_PER_PAYLOAD * 4
SYNTHETIC_VALUE = 0.5


def load_template_payload(payload_file: Optional[Path]) -> array:
    """Load one big-endian float32 mini-batch or create a smoke-test payload."""
    if payload_file is None:
        return array("f", [SYNTHETIC_VALUE]) * FLOATS_PER_PAYLOAD

    raw_bytes = payload_file.read_bytes()
    if len(raw_bytes) != BYTES_PER_PAYLOAD:
        raise ValueError(
            f"{payload_file} must contain exactly {BYTES_PER_PAYLOAD} "
            f"bytes, but contains {len(raw_bytes)}."
        )

    payload = array("f")
    payload.frombytes(raw_bytes)

    # The public binary format is explicitly big-endian.
    if sys.byteorder == "little":
        payload.byteswap()

    if len(payload) != FLOATS_PER_PAYLOAD:
        raise ValueError("Decoded payload length is incorrect.")

    return payload


def sum_payload(payload: array) -> float:
    """Force Python-side traversal of every float in one payload."""
    return float(sum(payload))


def validate_checksum(
    actual: float,
    expected: float,
) -> None:
    tolerance = max(1.0, abs(expected) * 1.0e-9)

    if abs(actual - expected) > tolerance:
        raise RuntimeError(
            f"Checksum mismatch: expected {expected}, observed {actual}."
        )


def print_protocol(
    payload_count: int,
    partition_count: int,
    warmup_runs: int,
    measured_runs: int,
    spark_version: str,
    payload_file: Optional[Path],
) -> None:
    aggregate_gib = (
        payload_count
        * BYTES_PER_PAYLOAD
        / (1024 ** 3)
    )

    print("\n=== Memory-pathway benchmark ===")
    print("Implementation: PySpark")
    print(f"Python: {platform.python_version()}")
    print(f"PySpark package: {pyspark_version}")
    print(f"Spark runtime: {spark_version}")
    print(
        "Payload source: "
        + (
            str(payload_file)
            if payload_file is not None
            else "synthetic smoke-test payload"
        )
    )
    print(
        "Payload shape: "
        f"{MINI_BATCH_SIZE} x {HEIGHT} x {WIDTH} x {CHANNELS}"
    )
    print(f"Values per payload: {FLOATS_PER_PAYLOAD:,} float32")
    print(
        f"Raw bytes per payload: {BYTES_PER_PAYLOAD:,} "
        f"({BYTES_PER_PAYLOAD / (1024 ** 2):.2f} MiB)"
    )
    print(
        f"Payloads: {payload_count}; "
        f"aggregate raw data: {aggregate_gib:.3f} GiB"
    )
    print(
        f"Partitions: {partition_count}; "
        f"warm-up runs: {warmup_runs}; "
        f"measured runs: {measured_runs}"
    )
    print(
        "Python representation: array('f') "
        "(single-precision contiguous array)"
    )
    print(
        "Timed operation: cached payload traversal, "
        "Python-side sum, and checksum reduction."
    )
    print(
        "No forced garbage collection is performed; "
        "runtime GC occurring during traversal is included."
    )
    print("================================\n")


def run_benchmark(arguments: argparse.Namespace) -> None:
    template_payload = load_template_payload(arguments.payload_file)
    template_bytes = template_payload.tobytes()
    checksum_per_payload = float(sum(template_payload))
    expected_checksum = (
        arguments.payloads * checksum_per_payload
    )

    spark = (
        SparkSession.builder
        .appName("PySparkMemoryPathBenchmark")
        .master("local[*]")
        .config("spark.driver.memory", "8g")
        .config("spark.python.worker.reuse", "true")
        .config("spark.rdd.compress", "false")
        .config(
            "spark.default.parallelism",
            str(arguments.partitions),
        )
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    context = spark.sparkContext
    context.setLogLevel("WARN")

    try:
        template_broadcast = context.broadcast(template_bytes)

        def create_payload(_: int) -> array:
            payload = array("f")
            payload.frombytes(template_broadcast.value)
            return payload

        payload_rdd = (
            context
            .parallelize(
                range(arguments.payloads),
                arguments.partitions,
            )
            .map(create_payload)
            .persist(StorageLevel.MEMORY_ONLY)
        )

        # Materialize all payloads before warm-up and measured runs.
        materialized_payloads = payload_rdd.count()
        if materialized_payloads != arguments.payloads:
            raise RuntimeError(
                "Unexpected materialized payload count: "
                f"{materialized_payloads}"
            )

        template_broadcast.destroy()

        print_protocol(
            arguments.payloads,
            arguments.partitions,
            arguments.warmup_runs,
            arguments.measured_runs,
            context.version,
            arguments.payload_file,
        )

        for run_index in range(1, arguments.warmup_runs + 1):
            checksum = payload_rdd.map(sum_payload).sum()
            validate_checksum(checksum, expected_checksum)
            print(
                f"Warm-up {run_index}/{arguments.warmup_runs} "
                f"complete; checksum={checksum:.6f}"
            )

        elapsed_times: List[float] = []

        for run_index in range(1, arguments.measured_runs + 1):
            start = time.perf_counter()
            checksum = payload_rdd.map(sum_payload).sum()
            elapsed = time.perf_counter() - start

            validate_checksum(checksum, expected_checksum)
            elapsed_times.append(elapsed)

            print(
                f"Measured run {run_index}/"
                f"{arguments.measured_runs}: "
                f"{elapsed:.6f} s; checksum={checksum:.6f}"
            )

        mean = statistics.fmean(elapsed_times)
        sample_sd = (
            statistics.stdev(elapsed_times)
            if len(elapsed_times) >= 2
            else 0.0
        )

        print(
            "PySpark traversal mean ± sample SD: "
            f"{mean:.6f} ± {sample_sd:.6f} s "
            f"(n={len(elapsed_times)})"
        )

        payload_rdd.unpersist(blocking=False)
    finally:
        spark.stop()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the 100-payload PySpark memory-pathway benchmark."
        )
    )
    parser.add_argument("--payloads", type=int, default=100)
    parser.add_argument("--partitions", type=int, default=100)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-runs", type=int, default=5)
    parser.add_argument(
        "--payload-file",
        type=Path,
        default=None,
        help=(
            "Optional big-endian float32 file containing one "
            "64x224x224x3 preprocessed mini-batch."
        ),
    )
    arguments = parser.parse_args()

    for name in ("payloads", "partitions", "measured_runs"):
        if getattr(arguments, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive.")

    if arguments.warmup_runs < 0:
        parser.error("--warmup-runs must be non-negative.")

    if (
        arguments.payload_file is not None
        and not arguments.payload_file.is_file()
    ):
        parser.error("--payload-file does not exist.")

    return arguments


if __name__ == "__main__":
    run_benchmark(parse_arguments())
