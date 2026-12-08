"""
EspLink.py  -  talks to the ESP32 over its WiFi network (shared by MotorLogger.py and LivePredict.py)

    ESP32 -> PC : GET /api/pcfeed   status + newest FFT spectrum (only while the PC link is on)
    PC -> ESP32 : GET /api/pred     random-forest label + confidence for the dashboard
                  GET /api/cmd      commands (relearn, stop, PC link on/off)

The PC link is switched on/off on the dashboard ("PC link" card), with 'p' on the serial
monitor, or from here with --enable-link.
"""
import json
import math
import urllib.error
import urllib.parse
import urllib.request

from Features import spectrum_features, SPEC_FEATURES

NET_ERRORS = (urllib.error.URLError, OSError, ValueError)

# ESP32 state numbers mapped to names
STATE_NAMES = ["IDLE", "STARTING", "LEARNING", "NORMAL", "WARNING", "FAULT"]

# CSV column name paired with the matching key in the ESP32's status JSON
FIELDS = [
    # counters from the ESP32
    ("esp_epoch", "ep"),
    ("esp_uptime_s", "up"),
    # measured features (time domain / Goertzel)
    ("irms_A", "i"),
    ("vrms_V", "v"),
    ("power_W", "p"),
    ("pf", "pf"),
    ("crest", "cr"),
    ("thd", "thd"),
    ("sideband", "sb"),
    ("ripple", "rp"),
    ("freq_Hz", "f"),
    # FFT / waveform-shape features (new firmware)
    ("ipk_A", "pk"),
    ("asym", "as"),
    ("noise_rel", "nz"),
    ("spk_rel", "sr"),
    ("spk_Hz", "sf"),
    ("spec_ok", "sv"),
    # ESP32's own baseline results (kept for reference, not used for training)
    ("esp_dev_pct", "dev"),
    ("esp_score", "sc"),
    ("esp_health", "h"),
    ("esp_match", "lab"),
    ("baseline_valid", "bv"),
    ("calibrated", "cal"),
    ("supply_flag", "sup"),
    # sampling health checks
    ("fs_measured", "fs"),
    ("overruns", "ov"),
]
# Raw signal checks, stored under "raw" in the JSON
RAW_FIELDS = [("clip_I", "ci"), ("clip_V", "cv"), ("bias_I", "bi"), ("bias_V", "bv"),
              ("pp_I", "pi"), ("pp_V", "pv")]
# Spectrum info added by the PC
SPEC_COLUMNS = ["spec_epoch"] + SPEC_FEATURES

# Every column the PC can build from one feed (MotorLogger adds pc_time / run_id / label / state)
FEED_COLUMNS = [c for c, _ in FIELDS] + [c for c, _ in RAW_FIELDS] + SPEC_COLUMNS + ["esp_msg"]


class LinkOff(Exception):
    """The ESP32 answered, but its PC link switch is off."""


def get_json(base, path, timeout=2.0):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def send_cmd(base, query):
    """query like 'c=relearn' or 'c=pclink&on=1'. Returns True if the ESP32 accepted it."""
    return bool(get_json(base, "/api/cmd?" + query).get("ok"))


def enable_link(base):
    return send_cmd(base, "c=pclink&on=1")


def read_feed(base, timeout=3.0):
    """Status + spectrum. Raises LinkOff if the switch is off, NET_ERRORS if unreachable."""
    d = get_json(base, "/api/pcfeed", timeout)
    if not d.get("link"):
        raise LinkOff()
    return d


def send_prediction(base, label, conf):
    q = urllib.parse.urlencode({"lab": label or "", "conf": f"{conf:.3f}"})
    return get_json(base, "/api/pred?" + q)


def state_name(status):
    st = int(status.get("st", 0))
    return STATE_NAMES[st] if 0 <= st < len(STATE_NAMES) else str(st)


def row_from_feed(feed):
    """One dict {column: value} from a /api/pcfeed reply (keys = FEED_COLUMNS)."""
    d = feed.get("status", {})
    raw = d.get("raw", {})
    row = {c: d.get(k, "") for c, k in FIELDS}
    row.update({c: raw.get(k, "") for c, k in RAW_FIELDS})
    sp = feed.get("spec", {}) or {}
    if sp.get("ok"):
        feats = spectrum_features(sp.get("a", []), sp.get("df", 0), sp.get("fund", 0), sp.get("fhz", 0))
        row["spec_epoch"] = sp.get("ep", "")
    else:
        feats = {k: float("nan") for k in SPEC_FEATURES}
        row["spec_epoch"] = ""
    for k, v in feats.items():
        row[k] = "" if (isinstance(v, float) and math.isnan(v)) else round(v, 6)
    row["esp_msg"] = d.get("msg", "")
    return row
