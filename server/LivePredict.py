#!/usr/bin/env python3
"""
LivePredict.py  -  runs the trained random forest live and shows its answer on the ESP32 dashboard

How To Use:
  * Train a model first (python server/Train_RF.py  ->  server/motor_rf.joblib).
  * Join the ESP32's WiFi network "MotorMonitor-T15" and turn the PC link on
    (dashboard "PC link" card, 'p' on the serial monitor, or --enable-link).
  * python server/LivePredict.py
Every second it reads /api/pcfeed, builds the same features the model was trained on, and sends
the predicted label + confidence to /api/pred. The phone dashboard shows it in the PC link card.
It is display only: the ESP32's own Warning / Fault logic is not affected.
"""
import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path

import joblib
import pandas as pd

from EspLink import NET_ERRORS, LinkOff, enable_link, read_feed, row_from_feed, send_prediction, state_name

DEFAULT_MODEL = Path(__file__).resolve().parent / "motor_rf.joblib"


def to_float(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def main():
    ap = argparse.ArgumentParser(description="Send live random-forest predictions to the ESP32 dashboard.")
    ap.add_argument("--host", default="192.168.4.1", help="ESP32 address (default 192.168.4.1)")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help=f"trained model (default {DEFAULT_MODEL})")
    ap.add_argument("--smooth", type=int, default=5,
                    help="average the class probabilities over this many seconds (default 5, 1 = off)")
    ap.add_argument("--enable-link", action="store_true", help="switch the ESP32's PC link on first")
    args = ap.parse_args()
    base = "http://" + args.host

    # Load the model and the feature list it was trained with
    try:
        bundle = joblib.load(args.model)
    except FileNotFoundError:
        print(f"No model at {args.model}. Run python server/Train_RF.py first.")
        sys.exit(1)
    model, features = bundle["model"], list(bundle["features"])
    classes = list(model.classes_)
    print(f"Model: {args.model}  ({bundle.get('feature_set', '?')} features: {len(features)}, "
          f"classes: {', '.join(classes)})")

    if args.enable_link:
        try:
            print("PC link switched on." if enable_link(base) else "ESP32 rejected the PC link command.")
        except NET_ERRORS as e:
            print(f"Could not reach the ESP32 at {base}: {e}")
            sys.exit(1)

    history = deque(maxlen=max(1, args.smooth))
    last_ep = None
    cleared = False
    warned = None
    print(f"Polling {base}/api/pcfeed   (Ctrl+C to stop)")

    try:
        while True:
            # Read the newest data, wait and retry if the ESP32 can't be reached or the link is off
            try:
                feed = read_feed(base)
                if warned:
                    print("\nConnected.")
                    warned = None
            except LinkOff:
                if warned != "link":
                    print("\nThe ESP32's PC link is OFF. Turn it on in the dashboard (PC link card), "
                          "send 'p' on the serial monitor, or rerun with --enable-link. Waiting...")
                    warned = "link"
                time.sleep(1.0)
                continue
            except NET_ERRORS as e:
                if warned != "net":
                    print(f"\nESP32 not reachable ({e}). Is the PC on the MotorMonitor-T15 WiFi? Retrying...")
                    warned = "net"
                time.sleep(1.0)
                continue

            d = feed.get("status", {})
            ep = d.get("ep")
            if ep is None or ep == last_ep:
                time.sleep(0.25)
                continue
            last_ep = ep

            # Motor off or starting: clear the dashboard prediction and the smoothing history
            state = state_name(d)
            if state in ("IDLE", "STARTING"):
                history.clear()
                if not cleared:
                    try:
                        send_prediction(base, "", 0.0)
                    except NET_ERRORS:
                        pass
                    cleared = True
                print(f"\r[{state:8s}] motor off / starting - no prediction{' ' * 30}", end="", flush=True)
                continue

            # Same features the model was trained on
            row = row_from_feed(feed)
            x = pd.DataFrame([[to_float(row.get(c)) for c in features]], columns=features)
            if x.isna().any(axis=None):
                missing = [c for c in features if math.isnan(x.at[0, c])]
                print(f"\r[{state:8s}] waiting for {', '.join(missing[:3])} (needs a valid spectrum)"
                      f"{' ' * 10}", end="", flush=True)
                continue

            # Predict, smooth over the last few seconds, send to the ESP32
            history.append(model.predict_proba(x)[0])
            avg = sum(history) / len(history)
            k = int(avg.argmax())
            label, conf = classes[k], float(avg[k])
            try:
                send_prediction(base, label, conf)
                cleared = False
            except NET_ERRORS as e:
                print(f"\nCould not send prediction: {e}")
            print(f"\r[{state:8s}] t={ep:6d}  RF: {label:16s} {100 * conf:5.1f}%  "
                  f"(I={d.get('i', 0):.3f} A){' ' * 10}", end="", flush=True)
    except KeyboardInterrupt:
        try:
            send_prediction(base, "", 0.0)   # clear the dashboard on exit
        except NET_ERRORS:
            pass
        print("\nStopped.")


if __name__ == "__main__":
    main()
