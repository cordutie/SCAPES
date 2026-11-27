"""Run queue: runs the lines of a text file one at a time, from the current directory, and records each in a status csv."""
import argparse
import csv
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

POLL_S = 20


# the non-empty lines that are not comments, read again each time (lines may be appended while the queue runs)
def read_commands(path):
    lines = Path(path).read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


# the commands already in the status file (finished, whatever their return code)
def finished_commands(status):
    if not Path(status).exists():
        return set()
    with open(status, newline="") as f:
        return {row["command"] for row in csv.DictReader(f)}


# appends one finished command to the status file, with the header when the file is new
def record(status, command, start, end, returncode):
    new = not Path(status).exists()
    with open(status, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["command", "start", "end", "returncode"])
        if new:
            writer.writeheader()
        writer.writerow({"command": command, "start": start, "end": end, "returncode": returncode})


# runs the pending commands in order; without follow it returns when none is pending, with follow it waits until
# <queue>.STOP exists. A failing command does not stop the queue.
def run_queue(path, follow=False):
    status = str(path) + ".status.csv"
    stop = Path(str(path) + ".STOP")
    while True:
        done = finished_commands(status)
        pending = [c for c in read_commands(path) if c not in done]
        if pending:
            command = pending[0]
            start = datetime.now().isoformat(timespec="seconds")
            code = subprocess.run(command, shell=True).returncode
            record(status, command, start, datetime.now().isoformat(timespec="seconds"), code)
            continue
        if not follow or stop.exists():
            return
        time.sleep(POLL_S)


def main():
    p = argparse.ArgumentParser(description="Run the lines of a queue file one at a time.")
    p.add_argument("--file", required=True)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    run_queue(os.path.abspath(args.file), follow=args.follow)


if __name__ == "__main__":
    main()
