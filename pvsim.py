"""Hourly energy-balance simulator for the Bunyaruguru stand-alone PV system."""
import numpy as np, pandas as pd

LAT, LON, TZ, ALB = -0.2617, 30.1036, 3.0, 0.20
TILT, AZIM = 10.0, 0.0            # azimuth measured from NORTH (0 = facing north)
GAMMA  = -0.0034                  # power temp coefficient /degC
UC, UV = 29.0, 0.0                # Faiman cell-temperature model
L_SOIL, L_MISM, L_WIRE, ETA_INV = 0.03, 0.02, 0.015, 0.965
ETA_C, ETA_D = 0.975, 0.975       # ~95% round trip (LFP)
SOC_MIN = 0.20

# ---------- load ----------
BASE24, NIGHT_W, OFFICE_KWH = 79.0, 108.0, 16.608   # W, W, kWh spread over 09:00 block

def build_load(idx):
    """Hourly load in kWh. Mon-Sat office 08:00-16:59; night lighting 18:00-05:59."""
    h, dow = idx.hour.values, idx.day_of_week.values      # Mon=0 .. Sun=6
    kwh = np.full(len(idx), BASE24/1000.0)
    kwh += np.where((h >= 18) | (h < 6), NIGHT_W/1000.0, 0.0)
    kwh += np.where((dow != 6) & (h >= 8) & (h < 17), OFFICE_KWH/9.0, 0.0)
    return kwh

# ---------- solar geometry ----------
def solar_pos(idx):
    """Zenith and azimuth (from north, clockwise) at the mid-point of each hour."""
    t = idx + pd.Timedelta(minutes=30)
    doy = t.day_of_year.values.astype(float)
    frac = t.hour.values + 0.5
    B = np.radians(360.0/365.0*(doy - 81))
    eot = 9.87*np.sin(2*B) - 7.53*np.cos(B) - 1.5*np.sin(B)       # minutes
    tst = frac*60 + 4*(LON - 15*TZ) + eot                          # true solar time, min
    ha  = np.radians(tst/4.0 - 180.0)
    dec = np.radians(23.45*np.sin(np.radians(360.0/365.0*(284 + doy))))
    lat = np.radians(LAT)
    cosz = np.sin(lat)*np.sin(dec) + np.cos(lat)*np.cos(dec)*np.cos(ha)
    cosz = np.clip(cosz, -1, 1)
    z = np.arccos(cosz)
    sinz = np.sin(z)
    cos_az = np.where(sinz > 1e-6,
                      (np.sin(dec)*np.cos(lat) - np.cos(dec)*np.sin(lat)*np.cos(ha))/np.where(sinz>1e-6,sinz,1),
                      1.0)
    az = np.arccos(np.clip(cos_az, -1, 1))
    az = np.where(ha > 0, 2*np.pi - az, az)        # afternoon -> west of north-south line
    return z, az

def poa(ghi, dhi, dni, z, az, tilt=None, azim=None):
    """Plane-of-array irradiance, isotropic sky, with a b0 IAM on the beam term.

    NASA POWER's published DNI does not close with GHI-DHI (about 9% low at this
    site), so the beam is re-derived from GHI minus DHI to keep the energy
    balance consistent.  cos(z) is floored at 85 deg to avoid a low-sun blow-up.
    """
    b = np.radians(TILT if tilt is None else tilt)
    g = np.radians(AZIM if azim is None else azim)
    cosz = np.clip(np.cos(z), 0.0, 1.0)
    bh = np.maximum(ghi - dhi, 0.0)
    dni_c = np.where(cosz > 0.087, bh/np.maximum(cosz, 0.087), 0.0)
    dni_c = np.minimum(dni_c, 1100.0)
    cos_aoi = np.cos(z)*np.cos(b) + np.sin(z)*np.sin(b)*np.cos(az - g)
    cos_aoi = np.clip(cos_aoi, 0, 1)
    iam = np.where(cos_aoi > 0.01, 1 - 0.05*(1/np.maximum(cos_aoi, 0.01) - 1), 0.0)
    iam = np.clip(iam, 0, 1)
    beam = dni_c*cos_aoi*iam
    diff = dhi*(1 + np.cos(b))/2
    refl = ghi*ALB*(1 - np.cos(b))/2
    return beam + diff + refl

def unit_generation(df, tilt=None, azim=None):
    """AC energy available per installed kWp, kWh per hour."""
    z, az = solar_pos(df.index)
    g_poa = poa(df.GHI.values, df.DHI.values, df.DNI.values, z, az, tilt, azim)
    tcell = df.Tamb.values + g_poa/(UC + UV*df.WS.values)
    dc = (g_poa/1000.0)*(1 + GAMMA*(tcell - 25.0))
    dc = np.maximum(dc, 0.0)
    return dc*(1-L_SOIL)*(1-L_MISM)*(1-L_WIRE)*ETA_INV, g_poa

# ---------- battery / dispatch ----------
def simulate(unit_gen, load, years, kwp, cap):
    """Vectorised over designs. kwp, cap are 1-D arrays of equal length.
    Returns per-design-per-year missing energy, load, unused energy (kWh)."""
    n = len(kwp)
    usable = cap*(1 - SOC_MIN)
    soc = usable.copy()                      # start full
    uy = np.unique(years); ymap = {y: i for i, y in enumerate(uy)}
    yi = np.array([ymap[y] for y in years])
    miss = np.zeros((n, len(uy))); unus = np.zeros((n, len(uy))); eload = np.zeros(len(uy))

    for t in range(len(load)):
        k = yi[t]
        gen = unit_gen[t]*kwp
        net = gen - load[t]
        eload[k] += load[t]
        chg = np.maximum(net, 0.0)
        dis = np.maximum(-net, 0.0)
        # charge
        room = usable - soc
        stored = np.minimum(chg*ETA_C, room)
        unus[:, k] += chg - stored/ETA_C
        soc += stored
        # discharge
        need = dis/ETA_D
        drawn = np.minimum(need, soc)
        soc -= drawn
        miss[:, k] += (need - drawn)*ETA_D
    return miss, unus, eload

def load_weather(path):
    df = pd.read_csv(path, usecols=["datetime_local","year","GHI_Wm2","DHI_Wm2","DNI_Wm2",
                                    "Tamb_C","WS10M_ms"])
    df.columns = ["ts","year","GHI","DHI","DNI","Tamb","WS"]
    df["ts"] = pd.to_datetime(df.ts)
    return df.set_index("ts")

# ---------- measured load profile ----------
SEC_EXTRA_W = 48.0     # 5 security + 4 signage lights @12W = 108 W, file has 60 W

def load_from_file(path, idx, night_fix=SEC_EXTRA_W):
    """Canonical (is_sunday, hour) profile from the PVsyst load CSV, mapped onto idx.
    night_fix is added 18:00-05:59 to correct the security/signage lighting count."""
    import datetime as _dt
    raw = [l.rstrip('\r\n') for l in open(path, encoding='cp1252')]
    data = [l for l in raw if l and not l.startswith('#')][2:]        # drop 'Date;P Load' and ';W'
    rec = []
    for l in data:
        d, p = l.split(';')
        t = _dt.datetime.strptime(d, '%d/%m/%y %H:%M')
        rec.append((t.weekday() == 6, t.hour, float(p)))
    prof = {}
    for sun, h, p in rec:
        prof.setdefault((sun, h), []).append(p)
    prof = {k: sum(v)/len(v) for k, v in prof.items()}
    sun = idx.day_of_week.values == 6
    hh  = idx.hour.values
    w = np.array([prof[(bool(s), int(h))] for s, h in zip(sun, hh)])
    w = w + np.where((hh >= 18) | (hh < 6), night_fix, 0.0)
    return w/1000.0
