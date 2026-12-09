"""Hour-by-hour battery energy balance for one stand-alone design."""
import numpy as np

ETA_C, ETA_D = 0.975, 0.975     # charge / discharge efficiency (~95% round trip, LFP)
SOC_MIN      = 0.20             # never discharge below 20% of nameplate

def simulate(unit_yield, load, kwp, cap_kwh, soc_min=SOC_MIN):
    """unit_yield: AC kWh per kWp per hour.  load: kWh per hour.
    Returns hourly soc, unmet energy, dumped surplus."""
    n = len(load)
    usable = cap_kwh*(1.0 - soc_min)
    soc = np.empty(n); unmet = np.zeros(n); dumped = np.zeros(n)
    s = usable                                     # start full
    for t in range(n):
        net = unit_yield[t]*kwp - load[t]
        if net >= 0:                               # surplus -> charge
            room = usable - s
            stored = min(net*ETA_C, room)
            s += stored
            dumped[t] = net - stored/ETA_C
        else:                                      # deficit -> discharge
            need = (-net)/ETA_D
            drawn = min(need, s)
            s -= drawn
            unmet[t] = (need - drawn)*ETA_D
        soc[t] = s
    return soc, unmet, dumped, usable

def llp(unmet, load):
    """Loss of Load Probability: share of demand the system failed to meet."""
    return unmet.sum()/load.sum()


def simulate_many(unit_yield, load, kwp, cap_kwh, years=None, soc_min=SOC_MIN):
    """Same model as simulate(), but many designs at once.

    kwp and cap_kwh are 1-D arrays of equal length: one entry per design.
    The time loop still runs in order (the recurrence demands it), but every
    design advances together inside numpy, so 400 designs cost barely more
    than one.  Returns unmet and dumped energy summed per design per year.
    """
    kwp = np.asarray(kwp, float); cap_kwh = np.asarray(cap_kwh, float)
    usable = cap_kwh*(1.0 - soc_min)
    s = usable.copy()

    if years is None:
        years = np.zeros(len(load), int)
    uy_list = np.unique(years)
    col = np.searchsorted(uy_list, years)
    unmet = np.zeros((len(kwp), len(uy_list)))
    dumped = np.zeros((len(kwp), len(uy_list)))
    eload = np.zeros(len(uy_list))

    for t in range(len(load)):
        k = col[t]
        eload[k] += load[t]
        net = unit_yield[t]*kwp - load[t]

        chg = np.maximum(net, 0.0)
        stored = np.minimum(chg*ETA_C, usable - s)
        s += stored
        dumped[:, k] += chg - stored/ETA_C

        need = np.maximum(-net, 0.0)/ETA_D
        drawn = np.minimum(need, s)
        s -= drawn
        unmet[:, k] += (need - drawn)*ETA_D

    return unmet, dumped, eload, uy_list
