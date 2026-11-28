"""thermo_lib.py : fonctions communes du projet MECA0002 (stockage de chaleur).

Convention : les températures sont en °C aux interfaces ; les conversions en K
sont faites ici, uniquement là où un logarithme ou T0 intervient.

Modèle du dispositif (2 capacités) :
    fer à lisser (plaques)  : C_f dTp/dt = P(t) - G (Tp - Tb) - h_f (Tp - Tamb)
    bloc étudié             : C_b dTb/dt = G (Tp - Tb) - h_b (Tb - Tamb)
Le thermostat du fer coupe P quand Tp >= T_set et la rétablit à T_set - hyst.
"""
from __future__ import annotations

import numpy as np

K0 = 273.15

# Propriétés de référence autour de 25 °C. u_cp couvre la dérive de cp avec la
# température (jusqu'à 100 °C) et la dispersion des tables. À remplacer par vos
# sources (cours, EES, CoolProp, fiches fournisseur) et à citer dans le rapport.
MATERIAUX = {
    "Aluminium": dict(rho=2700.0, cp=900.0, k=237.0, u_cp=0.04),
    "Cuivre": dict(rho=8960.0, cp=385.0, k=401.0, u_cp=0.03),
    "Acier": dict(rho=7850.0, cp=490.0, k=45.0, u_cp=0.06),
    "Brique": dict(rho=1800.0, cp=850.0, k=0.7, u_cp=0.10),
}


# --------------------------------------------------------------------------
# Géométrie et grandeurs de base
# --------------------------------------------------------------------------
def volume_bloc(dims_mm):
    L, l, e = dims_mm
    return L * l * e * 1e-9


def surface_bloc(dims_mm):
    L, l, e = dims_mm
    return 2.0 * (L * l + L * e + l * e) * 1e-6


def masse_bloc(materiau, dims_mm):
    return MATERIAUX[materiau]["rho"] * volume_bloc(dims_mm)


def energie_sensible(m, cp, Ti, Tf):
    """Premier principe pour un solide : ΔU = m cp ΔT  [J]."""
    return m * cp * (Tf - Ti)


def delta_S(C, Ti, Tf):
    """Variation d'entropie d'une capacité C [J/K] chauffée de Ti à Tf (°C)."""
    return C * np.log((Tf + K0) / (Ti + K0))


def exergie_stockee(m, cp, Ti, Tf, Tamb):
    """Exergie (travail utile) contenue dans le bloc chaud : ΔU - T0 ΔS  [J]."""
    return m * cp * ((Tf - Ti) - (Tamb + K0) * np.log((Tf + K0) / (Ti + K0)))


# --------------------------------------------------------------------------
# Bilans de la phase de chauffe et du refroidissement
# --------------------------------------------------------------------------
def bilan_chauffe(Eel, m, cp, Cf, Tbi, Tbf, Tpi, Tpf, Tamb):
    """Bilans d'énergie et d'entropie sur le système {bloc + fer}.

    Premier principe : Eel = ΔU_bloc + ΔU_fer + Q_pertes
    Second principe  : S_gen = ΔS_bloc + ΔS_fer + Q_pertes / T0
    (l'électricité est un travail pur : elle n'apporte pas d'entropie).
    """
    E_bloc = energie_sensible(m, cp, Tbi, Tbf)
    E_fer = Cf * (Tpf - Tpi)
    Q = Eel - E_bloc - E_fer
    T0 = Tamb + K0
    S_gen = delta_S(m * cp, Tbi, Tbf) + delta_S(Cf, Tpi, Tpf) + Q / T0
    Ex_bloc = exergie_stockee(m, cp, Tbi, Tbf, Tamb)
    return dict(
        Eel=Eel,
        E_bloc=E_bloc,
        E_fer=E_fer,
        Q_pertes=Q,
        eta_bloc=E_bloc / Eel,
        eta_bloc_fer=(E_bloc + E_fer) / Eel,
        Ex_bloc=Ex_bloc,
        eta_ex=Ex_bloc / Eel,
        S_gen=S_gen,
        Ex_detruite=T0 * S_gen,
    )


def sgen_refroidissement(m, cp, Ti, Tf, Tamb):
    """Entropie créée quand le bloc passe de Ti à Tf en cédant Q à l'ambiance."""
    Q = m * cp * (Ti - Tf)
    return Q / (Tamb + K0) - delta_S(m * cp, Tf, Ti)


def modele_refroidissement(t, T0, tau, Tamb):
    return Tamb + (T0 - Tamb) * np.exp(-t / tau)


def ajuster_refroidissement(t, T, Tamb):
    """Ajuste T(t) = Tamb + (T0 - Tamb) exp(-t/tau). Renvoie T0, tau, σ_tau, RMS."""
    from scipy.optimize import curve_fit

    t = np.asarray(t, float) - t[0]
    T = np.asarray(T, float)
    ok = (T - Tamb) > 1.0
    pente = np.polyfit(t[ok], np.log(T[ok] - Tamb), 1)[0]
    tau0 = -1.0 / pente if pente < 0 else 1000.0
    popt, pcov = curve_fit(
        lambda tt, T0, tau: modele_refroidissement(tt, T0, tau, Tamb),
        t, T, p0=[T[0], tau0],
    )
    rms = float(np.sqrt(np.mean((modele_refroidissement(t, popt[0], popt[1], Tamb) - T) ** 2)))
    return float(popt[0]), float(popt[1]), float(np.sqrt(pcov[1, 1])), rms


# --------------------------------------------------------------------------
# Nombres sans dimension (validité du modèle à température uniforme)
# --------------------------------------------------------------------------
def biot(h, materiau, dims_mm):
    """Bi = h Lc / k, avec Lc = V/A. Modèle à une température valable si Bi < 0,1."""
    Lc = volume_bloc(dims_mm) / surface_bloc(dims_mm)
    return h * Lc / MATERIAUX[materiau]["k"]


def temps_diffusion(materiau, epaisseur_mm):
    """Temps caractéristique pour que la chaleur traverse la demi-épaisseur : (e/2)²/α."""
    p = MATERIAUX[materiau]
    alpha = p["k"] / (p["rho"] * p["cp"])
    return (epaisseur_mm * 1e-3 / 2.0) ** 2 / alpha


# --------------------------------------------------------------------------
# Simulation du dispositif (dimensionnement)
# --------------------------------------------------------------------------
def simuler(P_nom, C_f, C_b, G, h_f, h_b, T_amb=20.0, T_set=200.0, hyst=10.0,
            Tb_cible=100.0, t_attente=150.0, t_fin=2400.0, t_max_chauffe=3600.0,
            dt=0.1):
    """Simule chauffe (thermostat), attente fer serré, puis refroidissement seul.

    Phase 1 : le fer chauffe, le thermostat cycle autour de T_set.
    Phase 2 : dès que Tb >= Tb_cible on débranche (t_off), le fer reste serré
              t_attente secondes pour que plaques et bloc s'équilibrent.
    Phase 3 : à t_ret on retire le fer (G = 0) et le bloc se refroidit seul.
    """
    n = int(t_fin / dt)
    t = np.arange(n + 1) * dt
    Tp = np.empty(n + 1)
    Tb = np.empty(n + 1)
    P = np.zeros(n + 1)
    Tp[0] = Tb[0] = T_amb
    on = True
    t_off = None
    t_ret = None
    for i in range(n):
        ti = t[i]
        if t_off is None and (Tb[i] >= Tb_cible or ti >= t_max_chauffe):
            t_off = ti
            t_ret = ti + t_attente
        if t_off is not None:
            on = False
        elif on and Tp[i] >= T_set:
            on = False
        elif (not on) and Tp[i] <= T_set - hyst:
            on = True
        P[i] = P_nom if on else 0.0
        retire = t_ret is not None and ti >= t_ret
        g = 0.0 if retire else G
        dTp = (P[i] - g * (Tp[i] - Tb[i]) - h_f * (Tp[i] - T_amb)) / C_f
        dTb = (g * (Tp[i] - Tb[i]) - h_b * (Tb[i] - T_amb)) / C_b
        Tp[i + 1] = Tp[i] + dTp * dt
        Tb[i + 1] = Tb[i] + dTb * dt
    P[n] = P[n - 1]
    E = np.concatenate([[0.0], np.cumsum(0.5 * (P[1:] + P[:-1]) * dt)])
    return dict(t=t, Tb=Tb, Tp=Tp, P=P, E=E, t_off=t_off, t_ret=t_ret)


# --------------------------------------------------------------------------
# Incertitudes par Monte-Carlo
# --------------------------------------------------------------------------
def monte_carlo(f, nominal, sigma, n=20000, seed=1):
    """Propage des incertitudes (gaussiennes, indépendantes) à travers f.

    nominal : dict nom -> valeur ; sigma : dict nom -> écart-type absolu.
    f reçoit des tableaux numpy et renvoie un dict nom -> tableau.
    Renvoie dict nom -> (moyenne, écart-type) et les tirages bruts.
    """
    rng = np.random.default_rng(seed)
    tirages = {}
    for k, v in nominal.items():
        s = sigma.get(k, 0.0)
        tirages[k] = rng.normal(v, s, n) if s > 0 else np.full(n, float(v))
    sortie = f(**tirages)
    stats = {k: (float(np.mean(v)), float(np.std(v, ddof=1))) for k, v in sortie.items()}
    return stats, sortie
