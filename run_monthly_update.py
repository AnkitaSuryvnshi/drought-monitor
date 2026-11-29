"""One command for the whole monthly refresh:  python run_monthly_update.py
Stops at the first step that fails so that bad data never reaches the dashboard files."""
import subprocess, sys

STEPS = [
    "update_latest.py",              # new months from Earth Engine
    "download_climate_drivers.py",   # latest ONI
    "calculate_spi.py",
    "calculate_vci.py",
    "calculate_gwsi.py",
    "calculate_composite_index.py",
    "verify_composite.py",
    "prepare_ml_dataset.py",
    "forecast_multi_horizon.py",     # forecasts 1-6 months, ranges, probabilities
    "forecast_next_month.py",        # the map and table on the Forecast screen
    "check_alerts.py",               # sends drought alerts (Telegram / email) if you set them up
]
for s in STEPS:
    print(f"\n=== {s} ===", flush=True)
    r = subprocess.run([sys.executable, s])
    if r.returncode != 0:
        sys.exit(f"STOPPED: {s} failed (exit code {r.returncode})")
print("\nAll steps finished. Dashboard files are up to date.")
