#!/usr/bin/env python3
"""
Fetch NASA POWER hourly data for a single point and write one merged CSV.

Default: Bunyaruguru, Uganda (lat -0.26, lon 30.11), 2001-2025.
Standard library only - no pip install needed. Python 3.8+.

Usage:
    python nasa_power_fetch.py
    python nasa_power_fetch.py --lat -0.26 --lon 30.11 --start 2001 --end 2025 --out my.csv
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

API = "https://power.larc.nasa.gov/api/temporal/hourly/point"

# NASA POWER parameter -> output column name.
# Hourly endpoint allows max 15 parameters per request; we use 8.
PARAMS = [
    ("ALLSKY_SFC_SW_DWN",  "GHI_Wm2"),       # global horizontal irradiance
    ("ALLSKY_SFC_SW_DIFF", "DHI_Wm2"),       # diffuse horizontal irradiance
    ("ALLSKY_SFC_SW_DNI",  "DNI_Wm2"),       # direct normal irradiance
    ("T2M",                "Tamb_C"),        # air temperature at 2 m
    ("WS10M",              "WS10M_ms"),      # wind speed at 10 m
    ("WS2M",               "WS2M_ms"),       # wind speed at 2 m
    ("RH2M",               "RH_pct"),        # relative humidity at 2 m
    ("PS",                 "Press_kPa"),     # surface pressure
]

FILL = -999.0          # NASA POWER missing-data flag
MAX_RETRIES = 5


def fetch_year(lat, lon, year, verbose=True):
    """Fetch one calendar year of hourly data, plus the last day of the previous year
    so that the shift from UTC to local time still yields a complete local year.
    Returns dict of {param: {YYYYMMDDHH: value}}."""
    first = f"{year - 1}1231" if year > 2001 else f"{year}0101"
    query = urllib.parse.urlencode({
        "parameters": ",".join(p for p, _ in PARAMS),
        "community": "RE",              # Renewable Energy community
        "longitude": lon,
        "latitude": lat,
        "start": first,
        "end": f"{year}1231",
        "format": "JSON",
        "time-standard": "UTC",         # convert to local time ourselves
    })
    url = f"{API}?{query}"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "solar-sizing/1.0"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return payload["properties"]["parameter"]
        except (urllib.error.URLError, urllib.error.HTTPError, ValueError, KeyError) as exc:
            if attempt == MAX_RETRIES:
                raise RuntimeError(f"{year}: failed after {MAX_RETRIES} attempts - {exc}") from exc
            wait = 5 * attempt
            if verbose:
                print(f"  {year}: attempt {attempt} failed ({exc}); retrying in {wait}s",
                      file=sys.stderr)
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser(description="Fetch NASA POWER hourly data to CSV.")
    ap.add_argument("--lat", type=float, default=-0.26)
    ap.add_argument("--lon", type=float, default=30.11)
    ap.add_argument("--start", type=int, default=2001, help="first year (hourly data begins 2001)")
    ap.add_argument("--end", type=int, default=2025, help="last year")
    ap.add_argument("--tz", type=float, default=3.0,
                    help="hours to add to UTC for the local-time column (Uganda = 3)")
    ap.add_argument("--out", default="nasa_power_hourly.csv")
    args = ap.parse_args()

    if args.start < 2001:
        sys.exit("NASA POWER hourly data starts 2001-01-01.")

    offset = timedelta(hours=args.tz)
    cols = [name for _, name in PARAMS]
    summary = []

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["datetime_utc", "datetime_local", "year", "month", "day",
                         "hour_local"] + cols)

        for year in range(args.start, args.end + 1):
            print(f"Fetching {year} ...", flush=True)
            data = fetch_year(args.lat, args.lon, year)

            stamps = sorted(data[PARAMS[0][0]].keys())
            ghi_sum = 0.0
            gaps = 0
            written = 0

            for stamp in stamps:
                t_utc = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=timezone.utc)
                t_loc = t_utc + offset
                if t_loc.year != year:
                    continue            # belongs to the neighbouring local year

                row = []
                for param, _ in PARAMS:
                    val = data.get(param, {}).get(stamp, FILL)
                    if val is None or float(val) <= FILL:
                        row.append("")          # blank = missing
                        gaps += 1
                    else:
                        row.append(round(float(val), 3))

                if row[0] != "":
                    ghi_sum += row[0]           # W/m2 over 1 h = Wh/m2

                writer.writerow([
                    t_utc.strftime("%Y-%m-%d %H:%M"),
                    t_loc.strftime("%Y-%m-%d %H:%M"),
                    t_loc.year, t_loc.month, t_loc.day, t_loc.hour,
                ] + row)
                written += 1

            summary.append((year, written, ghi_sum / 1000.0, gaps))
            print(f"  {written} hours, GHI {ghi_sum/1000:.0f} kWh/m2/yr, {gaps} missing values",
                  flush=True)
            time.sleep(1)                       # be polite to the API

    print(f"\nWrote {args.out} ({os.path.getsize(args.out)/1e6:.1f} MB)\n")
    print("Year  Hours   GHI kWh/m2/yr  Missing")
    for year, hours, ghi, gaps in summary:
        print(f"{year}  {hours:5d}   {ghi:12.0f}  {gaps:7d}")

    good = [g for _, _, g, _ in summary if g > 0]
    if good:
        print(f"\n{len(good)}-year mean GHI: {sum(good)/len(good):.0f} kWh/m2/yr")
        print(f"Range: {min(good):.0f} to {max(good):.0f} kWh/m2/yr")


if __name__ == "__main__":
    main()
