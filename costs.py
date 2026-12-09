"""Cost model built from SOLAR_ITEMS_PRICES-WALK_IN-15 (dealer list, 29/01/2026). All UGX."""

# --- equipment, straight off the price list ---
PV_PER_W        = 563.0        # MONOFACIAL JINKO SOLAR PANELS, UGX/W
BATT_UNIT       = 5_900_000.0  # CHLORIDE SOLAR LITHIUM 200AH 48V 10.24KWH (LV)
BATT_UNIT_KWH   = 10.24
BATT_ACCESS     = 271_400 + 41_300 + 88_500      # cable + CFE connector + wall bracket, per unit
INVERTER        = 3_373_800.0  # SOLAR RIIO SUN II 48/5KVA (TBB), hybrid, MPPT built in

# --- balance of system, from the mounting/accessory lines ---
# ~1 rail per 2 modules, clamps, L-feet, splices, grounding, MC4
MOUNT_PER_KWP   = 175_000.0
DC_BOS_PER_KWP  = 100_000.0    # DC cable, conduit, combiner
AC_BOS          = 1_200_000.0  # AC distribution, breakers, earthing
LABOUR_FRAC     = 0.15         # installation and commissioning

C_PV   = PV_PER_W*1000 + MOUNT_PER_KWP + DC_BOS_PER_KWP      # UGX per kWp
C_BATT = (BATT_UNIT + BATT_ACCESS)/BATT_UNIT_KWH             # UGX per kWh
C_FIX  = INVERTER + AC_BOS

# --- project economics ---
LIFE, DISC, REPL_YR, OM = 20, 0.10, 12, 0.015
DF_REPL = 1/(1+DISC)**REPL_YR
ANN_F   = (1-(1+DISC)**-LIFE)/DISC
USD     = 3750.0               # indicative only; all maths is in UGX

def capex(kwp, cap):
    eq = C_PV*kwp + C_BATT*cap + C_FIX
    return eq*(1 + LABOUR_FRAC)

def lcc(kwp, cap):
    """20-year lifecycle cost: capex + one battery replacement at year 12 + O&M."""
    cx = capex(kwp, cap)
    repl = C_BATT*cap*(1+LABOUR_FRAC)*DF_REPL
    return cx + repl + OM*cx*ANN_F

if __name__ == '__main__':
    print(f'PV      {C_PV:12,.0f} UGX/kWp   (${C_PV/USD:,.0f})')
    print(f'Battery {C_BATT:12,.0f} UGX/kWh   (${C_BATT/USD:,.0f})')
    print(f'Fixed   {C_FIX:12,.0f} UGX       (${C_FIX/USD:,.0f})')
    print(f'battery-per-kWh / PV-per-kWp ratio = {C_BATT/C_PV:.3f}   (earlier assumption 0.311)')
