#!/usr/bin/env python3
"""
Python client for the isolated Java-to-Python socket pathway described
in Section 5.3 of the paper.

The client receives one 64 x 224 x 224 x 3 float32 payload. The timed
interval begins immediately before the ready signal is sent and includes:

1. TCP transfer from the Java process;
2. assembly of the complete byte payload; and
3. conversion with struct.unpack into Python float objects.

Spark scheduling and neural-network computation are intentionally absent.
"""

from __future__ import annotations

import argparse
import socket
import statistics
import struct
import time
from typing import List, Tuple

READY_SIGNAL = b"\x01"
METADATA_FORMAT = "!II"
METADATA_BYTES = struct.calcsize(METADATA_FORMAT)
RECEIVE_BUFFER_BYTES = 1024 * 1024
EXPECTED_VALUE = 0.5


def receive_exact(connection: socket.socket, size: int) -> bytearray:
    """Receive exactly *size* bytes or raise ConnectionError."""
    payload = bytearray(size)
    view = memoryview(payload)
    offset = 0

    while offset < size:
        received = connection.recv_into(
            view[offset:],
            min(RECEIVE_BUFFER_BYTES, size - offset),
        )
        if received == 0:
            raise ConnectionError(
                f"Connection closed after {offset} of {size} bytes."
            )
        offset += received

    return payload


def receive_one_payload(host: str, port: int) -> Tuple[float, int, int]:
    """Receive and unpack one payload; return elapsed time and metadata."""
    with socket.create_connection((host, port)) as connection:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        metadata = receive_exact(connection, METADATA_BYTES)
        float_count, payload_bytes = struct.unpack(
            METADATA_FORMAT,
            metadata,
        )

        expected_bytes = float_count * struct.calcsize("!f")
        if payload_bytes != expected_bytes:
            raise ValueError(
                "Metadata mismatch: "
                f"{float_count} floats require {expected_bytes} bytes, "
                f"server announced {payload_bytes}."
            )

        start = time.perf_counter()
        connection.sendall(READY_SIGNAL)
        raw_payload = receive_exact(connection, payload_bytes)

        # struct.unpack fully materializes the Python tuple.
        unpacked_values = struct.unpack(
            f"!{float_count}f",
            raw_payload,
        )
        elapsed = time.perf_counter() - start

        # Validation is performed after the timed interval.
        if len(unpacked_values) != float_count:
            raise ValueError("Unpacked element count is incorrect.")

        if not (
            unpacked_values[0] == EXPECTED_VALUE
            and unpacked_values[-1] == EXPECTED_VALUE
        ):
            raise ValueError("Payload value validation failed.")

        return elapsed, float_count, payload_bytes


def run_benchmark(host: str, port: int, runs: int) -> None:
    elapsed_times: List[float] = []

    for run_index in range(1, runs + 1):
        elapsed, float_count, payload_bytes = receive_one_payload(
            host,
            port,
        )
        elapsed_times.append(elapsed)

        print(
            f"Run {run_index}/{runs}: {elapsed:.6f} s; "
            f"{float_count:,} float32 values; "
            f"{payload_bytes / (1024 ** 2):.2f} MiB"
        )

    mean = statistics.fmean(elapsed_times)
    sample_sd = (
        statistics.stdev(elapsed_times)
        if len(elapsed_times) >= 2
        else 0.0
    )

    print(
        "Socket transfer + struct.unpack mean ± sample SD: "
        f"{mean:.6f} ± {sample_sd:.6f} s (n={runs})"
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Receive and unpack the isolated 38.5 MB "
            "Java-to-Python benchmark payload."
        )
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument("--runs", type=int, default=1)
    arguments = parser.parse_args()

    if arguments.runs <= 0:
        parser.error("--runs must be positive.")

    return arguments


if __name__ == "__main__":
    args = parse_arguments()
    run_benchmark(args.host, args.port, args.runs)
