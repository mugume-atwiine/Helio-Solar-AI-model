# Helio Solar — ANN + GA sizing of a stand-alone PV system

Sizing the off-grid solar system for **Bunyaruguru Development SACCO**, Uganda
(latitude −0.2617, longitude 30.1036, 1339 m, UTC+3) using 25 years of hourly
weather, a physical simulator, and a neural-network surrogate searched by a
genetic algorithm.

Method follows Mohamad Nor et al. (2020), *Application of artificial neural
network in sizing a stand-alone photovoltaic system: a review*, IJPEDS 11(1)
342–349, and the solar-resource chapter of MEC4105 (Dr F. Mujjuni).

---

## Result

**12 × Jinko 550 W modules (6.60 kWp) + 2 × Chloride 10.24 kWh LV units (20.48 kWh)**

| | |
|---|---|
| Loss of load, 25 years | 0.014 % |
| Worst single year | 0.20 % |
| With 30 % load growth | 1.21 % |
| Autonomy | 0.83 day |
| Capex | 26,113,050 UGX |
| 20-year lifecycle cost | 34,065,617 UGX |
| Levelised | 268 UGX / kWh delivered |

Verified against the full 219,141-hour simulation, not against the surrogate.

---

## Pipeline

```
nasa_power_fetch.py   fetch 25 years of hourly NASA POWER data
      |
solarres.py           Erbs separation + Liu & Jordan transposition   (Chapter 2)
pvmodel.py            Faiman cell temperature, DC losses, inverter
pvsim.py              weather and load file readers
battery.py            hourly energy balance -> loss of load probability
      |
dataset.py            437 designs x 24 years x 5 load levels = 52,440 labelled rows
      |
   [ ANN ]            6-32-16-1, tanh, SGD momentum       (built in the notebook)
   [ ANFIS ]          anfis.py, Sugeno, 256 rules
      |
ga.py                 genetic algorithm over either surrogate
costs.py              Uganda dealer price list -> capex and lifecycle cost
```

## Running it

```bash
pip install -r requirements.txt
python nasa_power_fetch.py        # ~20 min, writes nasa_power_hourly.csv (19 MB)
jupyter notebook sacco_sizing.ipynb
```

Place `nasa_power_hourly.csv` and `Atwine_PVsyst_essential.csv` beside `config.py`.
All paths and the two run settings (tilt/azimuth, night-lighting correction) live
in `config.py`; nothing else has a path baked in.

The notebook runs top to bottom in roughly 2 hours on CPU, most of it training.

---

## What the study found

**The paper's 8-neuron recommendation does not transfer.** Across 4 seeds, 8 neurons
gave 2.71 ± 0.54 LLP points of error against 0.37 ± 0.05 for a 32+16 network.

**`tanh` beat `relu`**, halving the false-pass rate. The network is shallow, so
vanishing gradients never bite, and the target is smooth physics, which smooth
activations fit with fewer units.

**SGD with momentum beat Adam** by 2.4× on false passes across 3 seeds with no
overlap. On a deterministic, noise-free target, Adam's per-parameter scaling
buys little while momentum exploits the long shallow valley.

**L2 helped the classifier and harmed the regressor** — the classifier had a
train/validation gap of 1.56, the regressor 1.01. Regularisation treats a
diagnosed condition.

**The ANN beat ANFIS 16× on error.** Fuzzy rule bases grow as (sets)^(inputs), so
ANFIS could only afford 4 of the 6 features. It was also systematically
optimistic — the dangerous direction.

**Optimising to a constraint boundary is unsafe with any surrogate.** The GA drives
predicted LLP to exactly the target, so model error lands the true value on
either side at random. Aim below your requirement by the measured error.

**At Uganda prices, panels beat batteries almost everywhere.** A 2.5 kWh battery
step costs 3.67× a 0.5 kWp panel step, and the load is 86 % daytime. Battery
capacity buys autonomy and little else here.

---

## Limitations

No ground truth exists — there is no pyranometer or metered inverter at the site.
Validation is against physical identities (a flat collector returns exactly GHI;
components sum; no energy created), which proves the code is right, not the answer.
**The model was deliberately not validated against PVsyst**, since matching another
model proves only that two models share assumptions.

NASA POWER's solar grid is roughly 110 km. Its value here is the 25-year span,
which preserves the bad runs of weather a typical meteorological year averages away.

The diffuse fraction is inferred (Erbs, 53.8 %) not measured; NASA's own DHI says
49.3 % and there is no way to referee that without instruments.

The mounting coefficient is the largest single unknown: Uc = 29 assumes a
free-standing array, flush-roof is nearer 20 and costs 3.4 % of annual yield.
**Resolvable with a site visit, not a model.**

The battery model omits degradation, C-rate limits and temperature derating.
All three make the design look slightly better than it will be.

Costs are a dealer walk-in list dated 29/01/2026, subject to change, with "NETT"
ambiguous as to VAT. The inverter's MPPT voltage window must be checked against a
12-module string before purchase.

---

## Data

`nasa_power_hourly.csv` (19 MB) and the derived datasets are gitignored — regenerate
them with `nasa_power_fetch.py` and `dataset.py`. Trained models and fitted scalers
are gitignored too; the notebook rebuilds them.
