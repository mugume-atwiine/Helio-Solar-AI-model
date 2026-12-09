"""Turn the physics simulator into a labelled machine-learning dataset.

Each row is one (design, weather year, load level) combination:
    inputs  -> what an engineer knows before building anything
    label   -> the loss of load probability the simulator computed
"""
import numpy as np, pandas as pd
import config, pvsim, pvmodel, battery

LAT, LON, TZ = -0.2617, 30.1036, 3.0
SLOPE, AZIM  = 10.0, 0.0                       # azim 0 = facing south
KWP_GRID  = np.arange(3.0, 12.01, 0.5)         # 19 array sizes
CAP_GRID  = np.arange(5.0, 60.01, 2.5)         # 23 battery sizes
LOAD_MULT = [0.8, 0.9, 1.0, 1.15, 1.3]         # today, and plausible growth

FEATURES = ['kwp', 'cap_kwh', 'load_kwh', 'ghi_year', 'ghi_worst7', 'tmean']

def year_descriptors(wx):
    """Compress each weather year into three numbers the network can use."""
    g = pd.Series(wx.GHI.values/1000, index=wx.index)
    d = g.resample('D').sum()
    return pd.DataFrame({
        'ghi_year':   d.groupby(d.index.year).sum(),
        'ghi_worst7': d.rolling(7).mean().groupby(d.index.year).min(),
        'tmean':      pd.Series(wx.Tamb.values, index=wx.index).groupby(wx.index.year).mean(),
    })

def build(verbose=True):
    wx   = pvsim.load_weather(config.WEATHER)
    uy   = pvmodel.unit_yield(wx, LAT, LON, TZ, SLOPE, AZIM)
    base = pvsim.load_from_file(config.LOAD, wx.index, config.NIGHT_FIX_W)
    yrs  = wx.year.values
    desc = year_descriptors(wx)

    KW, CP = np.meshgrid(KWP_GRID, CAP_GRID, indexing='ij')
    kwp, cap = KW.ravel(), CP.ravel()

    rows = []
    for lm in LOAD_MULT:
        unmet, dumped, eload, uy_list = battery.simulate_many(uy, base*lm, kwp, cap, yrs)
        for j, y in enumerate(uy_list):
            if y == 2001:                      # 3 hours short, drop it
                continue
            rows.append(pd.DataFrame({
                'kwp': kwp, 'cap_kwh': cap, 'load_mult': lm,
                'load_kwh': eload[j],
                'ghi_year': desc.ghi_year[y], 'ghi_worst7': desc.ghi_worst7[y],
                'tmean': desc.tmean[y], 'year': y,
                'llp': unmet[:, j]/eload[j],
                'dumped_kwh': dumped[:, j],
            }))
        if verbose:
            print(f'  load x{lm}: done')
    return pd.concat(rows, ignore_index=True)

if __name__ == '__main__':
    config.check()
    d = build()
    d.to_csv(config.HERE/'mldata.csv', index=False)
    print(f'\n{len(d):,} samples written to mldata.csv')
