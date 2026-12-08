#!/usr/bin/env python3
"""
How To Use:
  * Join the ESP32's WiFi network "MotorMonitor-T15" from the PC.
  * Turn the PC link on (dashboard "PC link" card, 'p' on the serial monitor, or --enable-link).
  * Run this script. It polls http://192.168.4.1/api/pcfeed, writes one CSV row per 1-second
    epoch, and tags every row with the fault label you give it. The 0-500 Hz current spectrum of
    each row is saved next to it in <label folder>/spectra/<run_id>.csv.
"""
import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

from EspLink import (FEED_COLUMNS, NET_ERRORS, LinkOff, enable_link, read_feed, row_from_feed,
                     send_cmd, state_name)

# Which folder inside data/ each label is saved to
LABEL_FOLDERS = {
    "stable": "Stable",
    "overload": "Overload",
    "airflow_blocked": "Airflow Blocked",
    "misalignment": "Misalignment",
}
# Other spellings that are accepted for each label
ALIASES = {"normal": "stable", "healthy": "stable", "airflow": "airflow_blocked",
           "blocked": "airflow_blocked", "blocked_airflow": "airflow_blocked",
           "misaligned": "misalignment"}
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# One-off commands that --cmd can send
COMMANDS = {"relearn": "c=relearn", "stop": "c=stop",
            "link-on": "c=pclink&on=1", "link-off": "c=pclink&on=0"}


# Turn whatever the user typed into a standard label ("Airflow Blocked" becomes airflow_blocked)
def normalize_label(text):
    key = text.strip().lower().replace("-", " ").replace(" ", "_")
    while "__" in key:
        key = key.replace("__", "_")
    return ALIASES.get(key, key)


# Full list of CSV column names in order
HEADER = ["pc_time", "run_id", "label", "state"] + FEED_COLUMNS


def main():
    # Command-line options
    ap = argparse.ArgumentParser(description="Log ESP32 motor-monitor features to CSV.")
    ap.add_argument("--label", help="fault label for this run, e.g. stable / overload / "
                                    "airflow_blocked / misalignment")
    ap.add_argument("--host", default="192.168.4.1", help="ESP32 address (default 192.168.4.1)")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                    help=f"data folder containing the label folders (default {DEFAULT_DATA_DIR})")
    ap.add_argument("--duration", type=float, default=0,
                    help="stop after this many seconds (default: run until Ctrl+C)")
    ap.add_argument("--notes", default="", help="free-text notes saved in runs_index.csv")
    ap.add_argument("--all-states", action="store_true",
                    help="also log IDLE/STARTING epochs (default: skip them, because "
                         "the motor is off or still in its start-up surge)")
    ap.add_argument("--enable-link", action="store_true",
                    help="switch the ESP32's PC link on before logging")
    ap.add_argument("--no-spectrum", action="store_true",
                    help="do not save the raw spectrum file (band features are still logged)")
    ap.add_argument("--cmd", choices=list(COMMANDS), help="send a command to the ESP32 and exit")
    args = ap.parse_args()

    base = "http://" + args.host

    # Command mode: send the command and quit without logging
    if args.cmd:
        try:
            ok = send_cmd(base, COMMANDS[args.cmd])
            print(f"Command '{args.cmd}': {'ok' if ok else 'rejected'}")
        except NET_ERRORS as e:
            print(f"Could not reach the ESP32 at {base}: {e}")
            sys.exit(1)
        return
    if not args.label:
        ap.error("--label is required (e.g. --label stable)")

    # Check the label is one we know
    label = normalize_label(args.label)
    if label not in LABEL_FOLDERS:
        ap.error(f"unknown label '{args.label}'. Use one of: {', '.join(LABEL_FOLDERS)}")

    if args.enable_link:
        try:
            print("PC link switched on." if enable_link(base) else "ESP32 rejected the PC link command "
                  "(old firmware?).")
        except NET_ERRORS as e:
            print(f"Could not reach the ESP32 at {base}: {e}")
            sys.exit(1)

    # Pick the label's folder and build a unique file name from the start time
    data_dir = Path(args.data_dir)
    folder = data_dir / LABEL_FOLDERS[label]
    if not folder.exists():
        print(f"Creating folder {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    start = datetime.now()
    run_id = f"{label}_{start.strftime('%Y%m%d_%H%M%S')}"
    path = folder / (run_id + ".csv")
    spec_path = folder / "spectra" / (run_id + ".csv")

    print(f"Logging to {path}")
    print(f"Polling {base}/api/pcfeed   (Ctrl+C to stop)")

    # Counters for the end-of-run summary
    rows = 0
    spec_rows = 0
    last_ep = None
    missed = 0
    reboots = 0
    warned_offline = False
    warned_link = False
    t0 = time.monotonic()
    spec_f = None
    spec_w = None

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        f.flush()
        try:
            # Main loop: keep asking the ESP32 for new data until time is up or Ctrl+C
            while True:
                if args.duration and time.monotonic() - t0 >= args.duration:
                    break

                # Get the latest readings, wait and retry if the ESP32 can't be reached
                try:
                    feed = read_feed(base)
                    if warned_offline or warned_link:
                        print("\nConnected.")
                        warned_offline = warned_link = False
                except LinkOff:
                    if not warned_link:
                        print("\nThe ESP32's PC link is OFF. Turn it on in the dashboard (PC link card), "
                              "send 'p' on the serial monitor, or rerun with --enable-link. Waiting...")
                        warned_link = True
                    time.sleep(1.0)
                    continue
                except NET_ERRORS as e:
                    if not warned_offline:
                        print(f"\nESP32 not reachable ({e}). Is the PC on the MotorMonitor-T15 "
                              f"WiFi, and is the firmware new enough to have /api/pcfeed? Retrying...")
                        warned_offline = True
                    time.sleep(1.0)
                    continue

                d = feed.get("status", {})

                # Only save when the ESP32 has finished a new 1-second epoch
                ep = d.get("ep")
                if ep is None or ep == last_ep:
                    time.sleep(0.25)
                    continue

                # Detect an ESP32 reboot or skipped seconds
                if last_ep is not None:
                    if ep < last_ep:
                        reboots += 1
                        print("\nESP32 epoch counter went backwards - it probably rebooted.")
                    elif ep > last_ep + 1:
                        missed += ep - last_ep - 1
                        print(f"\nMissed {ep - last_ep - 1} epoch(s) (WiFi hiccup?).")
                last_ep = ep

                # Skip rows while the motor is off or still starting up
                state = state_name(d)
                if not args.all_states and state in ("IDLE", "STARTING"):
                    print(f"\r[{state:8s}] {d.get('msg', '')[:70]:70s}", end="", flush=True)
                    continue

                # Build one CSV row and save it straight away
                now = datetime.now().isoformat(timespec="milliseconds")
                feat = row_from_feed(feed)
                w.writerow([now, run_id, label, state] + [feat[c] for c in FEED_COLUMNS])
                f.flush()
                rows += 1

                # Raw spectrum next to it (one row per epoch, amplitude in A rms per FFT bin)
                sp = feed.get("spec", {}) or {}
                if not args.no_spectrum and sp.get("ok") and sp.get("a"):
                    if spec_w is None:
                        spec_path.parent.mkdir(parents=True, exist_ok=True)
                        spec_f = open(spec_path, "w", newline="")
                        spec_w = csv.writer(spec_f)
                        df_hz = float(sp.get("df", 0))
                        spec_w.writerow(["esp_epoch", "spec_epoch", "df_Hz", "fund_A", "fund_Hz"]
                                        + [f"f{k * df_hz:.2f}" for k in range(len(sp["a"]))])
                    spec_w.writerow([ep, sp.get("ep", ""), sp.get("df", ""), sp.get("fund", ""),
                                     sp.get("fhz", "")] + sp["a"])
                    spec_f.flush()
                    spec_rows += 1

                # Live status line in the terminal
                raw = d.get("raw", {})
                clip = " CLIPPING!" if raw.get("ci") or raw.get("cv") else ""
                print(f"\r[{state:8s}] rows={rows:5d}  I={d.get('i', 0):6.3f} A  "
                      f"P={d.get('p', 0):7.1f} W  PF={d.get('pf', 0):5.2f}  "
                      f"SB={d.get('sb', 0):.4f}  NZ={d.get('nz', 0):.4f}{clip}      ",
                      end="", flush=True)
        except KeyboardInterrupt:
            # Ctrl+C ends the run cleanly
            pass
        finally:
            if spec_f:
                spec_f.close()

    # End-of-run summary
    end = datetime.now()
    print(f"\nSaved {rows} rows to {path}  (missed epochs: {missed}, reboots: {reboots})")
    if spec_rows:
        print(f"Saved {spec_rows} spectra to {spec_path}")
    if rows == 0:
        print("No rows were logged. Check that the motor is running (state not IDLE/STARTING), "
              "or use --all-states.")

    # Add this run to data/runs_index.csv (one line per run)
    index = data_dir / "runs_index.csv"
    new = not index.exists()
    with open(index, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run_id", "label", "start", "end", "rows", "missed_epochs",
                        "reboots", "file", "notes"])
        w.writerow([run_id, label, start.isoformat(timespec="seconds"),
                    end.isoformat(timespec="seconds"), rows, missed, reboots,
                    str(path.relative_to(data_dir)), args.notes])


if __name__ == "__main__":
    main()
