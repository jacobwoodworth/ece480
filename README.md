## Steps To Run

### Setup

1. Power the ESP32 and connect the PC to MotorMonitor-T15 WiFi (password: motor-t15)
 
2. In a terminal on the PC, activate the venv (source .venv/bin/activate)

### Logging

To start the logger, the command is in the format:
`python server/MotorLogger.py --label {condition} --duration {duration}`

Note: {duration} is optional and pressing Ctrl+C will also end the logging.
Add `--enable-link` to switch the PC link on automatically.

For Normal Operation:
`python server/MotorLogger.py --label stable --duration {duration}`

For Overload:
`python server/MotorLogger.py --label overload --duration {duration}`

For Blocked Airflow:
`python server/MotorLogger.py --label "airflow blocked" --duration {duration}`

For Misalignment:
`python server/MotorLogger.py --label misalignment --duration {duration}`

Each run saves `data/<Label>/<run_id>.csv` (one row per second) and
`data/<Label>/spectra/<run_id>.csv` (the 0-500 Hz current spectrum for each row).

### Training

`python server/Dataset.py`

`python server/Train_RF.py`

### Live prediction on the dashboard

`python server/LivePredict.py`

Sends the trained model's label and confidence to the ESP32 every second. It appears in the
dashboard's "PC link" card.

### Commands

`python server/MotorLogger.py --cmd {relearn | stop | link-on | link-off}`
