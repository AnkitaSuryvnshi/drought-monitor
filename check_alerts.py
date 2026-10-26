"""Send a drought alert for the districts you care about.   Run:  python check_alerts.py   (add --dry to only print)

Reads:   data/forecast_next_month.csv   (written by forecast_next_month.py)
         alerts_config.json             (download it from the dashboard: Forecast screen -> Alerts), optional
Sends to (each one is optional, set the environment variables for the ones you want):
  Telegram:  TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
  Email:     SMTP_HOST, SMTP_PORT (default 587), SMTP_USER, SMTP_PASSWORD, ALERT_EMAIL_TO
Every run is also appended to data/alerts_log.csv."""
import json, os, smtplib, sys
from email.message import EmailMessage
from pathlib import Path
import pandas as pd

DRY = "--dry" in sys.argv
cfg = {"threshold": 0.5, "states": [], "districts": [], "max_rows": 25}
if Path("alerts_config.json").exists():
    cfg.update(json.load(open("alerts_config.json", encoding="utf-8")))

fc = pd.read_csv("data/forecast_next_month.csv")
label = pd.Timestamp(year=int(fc["forecast_year"].iloc[0]), month=int(fc["forecast_month"].iloc[0]), day=1).strftime("%B %Y")
hit = fc[fc["prob_drought"] >= cfg["threshold"]]
if cfg["states"]:
    hit = hit[hit["state"].isin(cfg["states"])]
if cfg["districts"]:
    hit = hit[hit["district"].isin(cfg["districts"])]
hit = hit.sort_values("prob_drought", ascending=False)

if hit.empty:
    print(f"No alert: no watched district has a drought chance of {cfg['threshold'] * 100:.0f}% or more for {label}.")
    sys.exit(0)

lines = [f"DROUGHT ALERT for {label}",
         f"{len(hit)} watched district(s) have a drought chance of {cfg['threshold'] * 100:.0f}% or more.", ""]
for _, r in hit.head(cfg["max_rows"]).iterrows():
    lines.append(f"- {r['district']}, {r['state']}: {r['prob_drought'] * 100:.0f}% chance "
                 f"(index {r['forecast_cdi2']:.2f}, likely {r['range_low_80']:.2f} to {r['range_high_80']:.2f})")
if len(hit) > cfg["max_rows"]:
    lines.append(f"...and {len(hit) - cfg['max_rows']} more. Open the dashboard for the full list.")
lines += ["", "This is a model forecast with modest skill beyond one month. Use it as an early-warning signal."]
msg = "\n".join(lines)
print(msg)

sent = []
if not DRY:
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if tok and chat:
        import requests
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": chat, "text": msg[:4000]}, timeout=30)
        print("Telegram:", "sent" if r.ok else f"FAILED {r.status_code} {r.text[:120]}")
        if r.ok:
            sent.append("telegram")
    host, to = os.environ.get("SMTP_HOST"), os.environ.get("ALERT_EMAIL_TO")
    if host and to:
        m = EmailMessage()
        m["Subject"], m["From"], m["To"] = f"Drought alert for {label}", os.environ.get("SMTP_USER", "alerts@localhost"), to
        m.set_content(msg)
        with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587"))) as s:
            s.starttls()
            if os.environ.get("SMTP_USER"):
                s.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASSWORD", ""))
            s.send_message(m)
        print("Email: sent")
        sent.append("email")
    if not sent:
        print("(Nothing sent: set the Telegram or email environment variables, or use --dry to preview.)")

log = pd.DataFrame([{"time": pd.Timestamp.now().isoformat(timespec="seconds"), "forecast_month": label,
                     "districts_alerted": len(hit), "sent_to": ",".join(sent) or ("dry run" if DRY else "none")}])
log.to_csv("data/alerts_log.csv", mode="a", header=not Path("data/alerts_log.csv").exists(), index=False)
