"""PV conversion: in-plane irradiance -> AC energy per kWp installed.

Chapter 2 ends at in-plane irradiance Gi. This module covers the conversion.

No parameter here is taken from any PVsyst run. Each is a published physical
model with a stated value and a stated uncertainty; cell 5b measures how much
each one actually moves the answer.

  Cell temperature (Faiman)  Tc = Tamb + Gi / (Uc + Uv * wind)
  DC power                   P = Pnom * (Gi/1000) * (1 + gamma (Tc - 25))
  then soiling, mismatch, wiring and inverter efficiency.

Everything is normalised PER kWp, so array size is a pure multiplier later.
"""
import numpy as np
import solarres as sr

GAMMA  = -0.0034      # power temperature coefficient, /degC  (-0.34 %/degC)
UC, UV = 29.0, 0.0    # Faiman coefficients, free-standing array
L_SOIL, L_MISM, L_WIRE, ETA_INV = 0.03, 0.02, 0.015, 0.965

def chain(wx, lat, lon, tz, slope_deg, azim_deg):
    """Returns a dict of the whole conversion chain, hourly, per kWp."""
    doy = wx.index.day_of_year.values.astype(float)
    hr  = wx.index.hour.values + 0.5
    r   = sr.in_plane(wx.GHI.values, doy, hr, lat, lon, tz, slope_deg, azim_deg)
    gi  = r['Gi']

    tcell = wx.Tamb.values + gi/(UC + UV*wx.WS.values)
    dc_stc   = gi/1000.0                                   # kWh/kWp if it were 25 degC
    dc_therm = dc_stc*(1 + GAMMA*(tcell - 25.0))
    after_soil = dc_therm*(1 - L_SOIL)
    after_mism = after_soil*(1 - L_MISM)
    after_wire = after_mism*(1 - L_WIRE)
    ac         = np.maximum(after_wire*ETA_INV, 0.0)

    return dict(GHI=wx.GHI.values/1000.0, Gi=gi/1000.0, Tcell=tcell,
                dc_stc=dc_stc, dc_therm=dc_therm, soil=after_soil,
                mism=after_mism, wire=after_wire, ac=ac)

def unit_yield(wx, lat, lon, tz, slope_deg, azim_deg):
    """AC kWh per kWp per hour - the single array the rest of the work needs."""
    return chain(wx, lat, lon, tz, slope_deg, azim_deg)['ac']
