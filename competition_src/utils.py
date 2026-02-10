
import argparse
import os
import psutil
import sys
import time
from pathlib import Path
from typing import Tuple

class TeeStream:
    def __init__(self, primary, secondary, mirror: bool) -> None:
        self.primary = primary
        self.secondary = secondary
        self.mirror = mirror

    def write(self, data: str) -> int:
        if self.mirror:
            self.primary.write(data)
        self.secondary.write(data)
        return len(data)

    def flush(self) -> None:
        if self.mirror:
            self.primary.flush()
        self.secondary.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.primary, "isatty", lambda: False)())


def setup_output(log_path: str, verbose: bool) -> Tuple[object, object, object]:
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_file, "w", buffering=1)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = TeeStream(original_stdout, log_handle, mirror=verbose)
    sys.stderr = TeeStream(original_stderr, log_handle, mirror=verbose)
    return original_stdout, original_stderr, log_handle


def print_ram_usage() -> None:
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    ram_gb = mem_info.rss / (1024 ** 3)
    print(f"[System] Current RAM Usage: {ram_gb:.2f} GB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hedge Fund Model Runner")
    parser.add_argument("--debug", action="store_true", help="Run a tiny slice for fast debugging.")
    parser.add_argument("--max-codes", type=int, default=None, help="Limit number of unique codes.")
    parser.add_argument("--max-rows", type=int, default=None, help="Limit number of rows after code filtering.")
    parser.add_argument("--base-dir", type=str, default=None, help="Base working directory for data + outputs.")
    parser.add_argument("--verbose", action="store_true", help="Print logs to console.")
    parser.add_argument("--log-file", type=str, default="logs/log.txt", help="Log file path.")
    parser.add_argument(
        "--models", 
        help="Comma-separated model names to run. Example: 'Ridge,RandomForest'.",
    )
    parser.add_argument("--rows-per-chunk", type=int, default=200000, help="Number of rows per processing chunk.")
    parser.add_argument("--chunks-per-run", type=int, default=None, help="Stop after N chunks.")
    parser.add_argument(
        "--grouping",
        choices=["global", "code", "code_horizon"],
        default="code",
        help="Model grouping strategy. 'global'=single model, 'code'=per-code, 'code_horizon'=per-(code,horizon).",
    )
    return parser.parse_args()
