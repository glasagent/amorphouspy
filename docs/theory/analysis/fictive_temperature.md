# Fictive Temperature

The fictive temperature $T_f$ is the temperature at which the structure of a glass would be in equilibrium with the supercooled liquid. For a glass made by a linear quench it is read off the cooling curve: a property $y(T)$ such as the potential energy, enthalpy or volume follows the liquid line at high temperature and the glass line at low temperature, and $T_f$ is the intersection of both lines (Tool's definition). At the high cooling rates of MD ($10^{11}$–$10^{13}$ K/s), $T_f$ is typically several hundred K above the experimental glass transition temperature and decreases roughly logarithmically with the cooling rate (Vollmayr, Kob & Binder, *Phys. Rev. B* **54**, 15808 (1996)).

`amorphouspy` fits $T_f$ from the thermo output recorded during the cooling stage of a [melt-quench](../workflows/melt_quench.md) simulation. No additional MD is required.

---

## Method

1. **Binning.** The instantaneous data is averaged in temperature bins (default 25 K) of the *measured* temperature, which lags behind the thermostat target at MD cooling rates.
2. **Two-line fit.** A continuous two-segment line

    $$
    y(T) = a + b\,(T - T_f) + c\,\max(T - T_f, 0)
    $$

    is fitted by scanning $T_f$ on a fine grid. $b$ is the glass slope and $b + c$ the liquid slope.

3. **Hyperbola fit (default).** At MD cooling rates the transition is broad, which makes the sharp two-line fit depend strongly on the fitting window. The default therefore refines the two-line result with a hyperbola that has the two lines as asymptotes (Patrone et al., *Polymer* **87**, 246 (2016)):

    $$
    y(T) = a + b\,(T - T_f) + c\left[\frac{T - T_f}{2} + \sqrt{\frac{(T - T_f)^2}{4} + w^2}\right]
    $$

    $w$ (`transition_width`) quantifies the broadening of the transition; at $T_f$ the curve lies $c\,w$ above the intersection of the asymptotes.

4. **Uncertainty.** A residual bootstrap on the binned curve gives `fictive_temperature_std`. It covers statistical noise only, not the systematic choice of model or window.

A fit whose $T_f$ lies within 10% of the edges of the fitting window is rejected, as no transition was found inside it.

### Quasi-slow quenching

For glasses made by [quasi-slow quenching](../workflows/melt_quench.md), the cooling stage alternates NVT-MD and energy minimisation, so its raw thermo output is not a cooling curve. The stage instead records the minimised (inherent-structure) energy and volume of every cycle. `fictive_temperature_from_melt_quench` fits these against the exact cycle temperatures and reports `quantity = "inherent_energy_pot"`.

- **Liquid branch:** above $T_f$ the inherent-structure energy decreases on cooling, as the liquid still samples deeper minima.
- **Glass branch:** below $T_f$ it decreases much more slowly. It isn't flat, because QSQ keeps annealing.
- **Trimming:** the first 10 % of the range are excluded by default (`trim_top`). There, the first minimisations shrink the box from the melt volume, which gives a transient drop.
- **System size:** the kink is weaker than for an equilibrium inherent-structure analysis and needs reasonably large systems. For 300 atoms with 10 K steps the uncertainty was about ±450 K. The minimised volume was too noisy at that size.

### Which property?

By default the **potential energy** is fitted. It is recorded for every protocol and its liquid branch is close to linear. The volume can be requested with `quantity="volume"`, but it is only meaningful for protocols that cool in NPT (BJP, SHIK, Yang2026) and its liquid branch can be strongly curved (e.g. SHIK), in which case the fit is rejected. For protocols that cool in NVT (PMMCS, BMP, Du/Teter), the energy-based $T_f$ refers to the fixed density of the melt. Energy- and volume-based fictive temperatures need not coincide, since enthalpy and volume relax differently (Li et al., *J. Chem. Phys.* **147**, 074501 (2017)).

---

## Usage

`run_melt_quench` fits $T_f$ automatically and returns it as `fictive_temperature` (`None` if the fit fails). To fit an existing melt-quench result:

```python
from amorphouspy import fictive_temperature_from_melt_quench, melt_quench_simulation

mq = melt_quench_simulation(structure, potential, thermostat="nose_hoover")
fit = fictive_temperature_from_melt_quench(mq["result"])
print(f"T_f = {fit['fictive_temperature']:.0f} ± {fit['fictive_temperature_std']:.0f} K")
```

The cooling stage is the stage with the largest temperature drop. The top 5% of the ramp (`trim_top`), where the system still lags behind the thermostat, are excluded unless `t_max` is given.

For arbitrary data use `fictive_temperature_from_cooling(temperature, value, method="hyperbola", t_min=None, t_max=None, bin_width=25.0, n_bootstrap=100)`.

### Returned keys

| Key | Description |
|---|---|
| `fictive_temperature`, `fictive_temperature_std` | $T_f$ and its bootstrap uncertainty (K) |
| `value_at_fictive_temperature` | Value at the intersection of the asymptotes |
| `slope_glass`, `slope_liquid` | Slopes of the glass and liquid lines (value per K) |
| `transition_width` | Hyperbola broadening $w$ (K); 0 for `method="two_line"` |
| `rmse` | Root-mean-square deviation of the fit from the binned curve |
| `method`, `quantity` | Fit model and fitted thermo key |
| `temperature_range` | Fitting window (K) |
| `binned_temperature`, `binned_value` | Binned cooling curve used for the fit |
