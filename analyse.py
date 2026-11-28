"""analyse.py : exploitation des mesures (premier et second principes + incertitudes).

Usage :
    python analyse.py config.json          # vos mesures
    python analyse.py --demo               # données simulées (test du programme)

Fichier CSV par essai (séparateur virgule, en-tête obligatoire) :
    t_s, Tb_C, Tplaque_C, Tamb_C, E_Wh
  - t_s      : temps depuis le début de l'essai [s]
  - Tb_C     : température du bloc [°C]
  - Tplaque_C: température d'une plaque du fer [°C]
  - Tamb_C   : température ambiante [°C]
  - E_Wh     : énergie cumulée lue au wattmètre depuis le début [Wh]. Cellules vides
               autorisées, mais relevez la valeur à t_off. Variante : colonne P_W
               (puissance en W) intégrée numériquement si E_Wh est absente.

Chronologie d'un essai : chauffe -> t_off (fer débranché) -> fer resté serré -> t_retrait
(fer écarté) -> refroidissement du bloc seul jusqu'à la fin de l'enregistrement.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import thermo_lib as tl


# --------------------------------------------------------------------------
# Lecture et outils numériques
# --------------------------------------------------------------------------
def lire_csv(chemin):
    d = np.genfromtxt(chemin, delimiter=",", names=True, dtype=float)
    return {n: np.atleast_1d(d[n]) for n in d.dtype.names}


def trapeze(x, y):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def moyenne_fenetre(t, y, t_centre, demi_largeur):
    m = (np.abs(t - t_centre) <= demi_largeur) & np.isfinite(y)
    if not m.any():
        raise ValueError(f"aucune mesure autour de t = {t_centre} s")
    return float(np.mean(y[m]))


def energie_electrique(d, t_off):
    """Énergie électrique consommée entre le début et t_off [J]."""
    t = d["t_s"]
    if "E_Wh" in d:
        ok = np.isfinite(d["E_Wh"])
        if ok.sum() >= 2:
            E0 = np.interp(t[0], t[ok], d["E_Wh"][ok])
            E1 = np.interp(t_off, t[ok], d["E_Wh"][ok])
            return float((E1 - E0) * 3600.0)
    if "P_W" in d:
        m = (t <= t_off) & np.isfinite(d["P_W"])
        return trapeze(t[m], d["P_W"][m])
    raise ValueError("il faut une colonne E_Wh (au moins 2 valeurs) ou P_W")


def releves_essai(chemin, run):
    """Grandeurs mesurées utiles d'un essai (nominales, sans incertitude)."""
    d = lire_csv(chemin)
    t = d["t_s"]
    t_off, t_ret = run["t_off_s"], run["t_retrait_s"]
    T_amb = float(np.nanmean(d["Tamb_C"]))
    mes = dict(
        Tbi=moyenne_fenetre(t, d["Tb_C"], t[0] + 10, 10),
        Tbf=moyenne_fenetre(t, d["Tb_C"], t_ret - 5, 5),
        Tpi=moyenne_fenetre(t, d["Tplaque_C"], t[0] + 10, 10),
        Tpf=moyenne_fenetre(t, d["Tplaque_C"], t_ret - 5, 5),
        Tamb=T_amb,
        E=energie_electrique(d, t_off),
    )
    return d, mes


# --------------------------------------------------------------------------
# Étalonnage du fer (essai à vide)
# --------------------------------------------------------------------------
def calibrer_fer(cfg):
    """Capacité thermique effective du fer : C_f = E_el / ΔT_plaque (essai sans bloc).

    On prend le début de la chauffe (ΔT_plaque = dT_cal, 40 K par défaut) pour que
    les pertes restent petites (environ 10 %). On ajoute 12 % d'incertitude de modèle (pertes pendant la chauffe).
    """
    run = cfg["fer"]["a_vide"]
    d = lire_csv(Path(cfg["_dossier"]) / run["fichier"])
    t, Tp = d["t_s"], d["Tplaque_C"]
    Tpi = moyenne_fenetre(t, Tp, t[0] + 10, 10)
    dT_cal = run.get("dT_cal", 40.0)
    i1 = int(np.argmax(np.nan_to_num(Tp, nan=-1e9) >= Tpi + dT_cal))
    if Tp[i1] < Tpi + dT_cal:
        raise ValueError("l'essai à vide n'atteint pas dT_cal : baisser dT_cal ou chauffer plus longtemps")
    E = energie_electrique(d, t[i1])
    dTp = float(Tp[i1] - Tpi)
    Cf = E / dTp
    s = cfg["incertitudes"]
    u_E = np.hypot(s["E_rel"] * E, s["E_res_Wh"] * 3600 / np.sqrt(12) * np.sqrt(2))
    u_rel = np.sqrt((u_E / E) ** 2 + (np.sqrt(2) * s["T_C"] / dTp) ** 2 + 0.12 ** 2)
    return float(Cf), float(Cf * u_rel)


# --------------------------------------------------------------------------
# Analyse d'un essai avec propagation d'incertitudes
# --------------------------------------------------------------------------
def analyser_essai(run, cfg, Cf, u_Cf):
    s = cfg["incertitudes"]
    mat = tl.MATERIAUX[run["materiau"]]
    d, mes = releves_essai(Path(cfg["_dossier"]) / run["fichier"], run)
    t = d["t_s"]
    m = run["masse_g"] * 1e-3
    t_ret = run["t_retrait_s"]

    # Refroidissement du bloc seul : ajustement exponentiel -> tau
    fin = run.get("t_fin_s", t[-1])
    sel = (t >= t_ret) & (t <= fin) & np.isfinite(d["Tb_C"])
    T0fit, tau, u_tau, rms = tl.ajuster_refroidissement(t[sel], d["Tb_C"][sel], mes["Tamb"])

    # Sortie du refroidissement observé (pour S_gen de la phase de refroidissement)
    T_fin_refr = float(np.mean(d["Tb_C"][sel][-5:]))

    def calcul(m, cp, Tbi, Tbf, Tpi, Tpf, Tamb, E, Cf, tau, T_fin):
        r = tl.bilan_chauffe(E, m, cp, Cf, Tbi, Tbf, Tpi, Tpf, Tamb)
        hA = m * cp / tau
        r.update(
            tau_min=tau / 60.0,
            hA=hA,
            S_gen_refr=tl.sgen_refroidissement(m, cp, Tbf, T_fin, Tamb),
        )
        return r

    nominal = dict(m=m, cp=mat["cp"], Tbi=mes["Tbi"], Tbf=mes["Tbf"], Tpi=mes["Tpi"],
                   Tpf=mes["Tpf"], Tamb=mes["Tamb"], E=mes["E"], Cf=Cf, tau=tau, T_fin=T_fin_refr)
    sigma = dict(
        m=s["m_g"] * 1e-3,
        cp=mat["u_cp"] * mat["cp"],
        Tbi=s["T_C"], Tbf=s["T_C"], Tpi=s["T_C"], Tpf=s["T_C"], Tamb=s["T_C"],
        E=np.hypot(s["E_rel"] * mes["E"], s["E_res_Wh"] * 3600 / np.sqrt(12) * np.sqrt(2)),
        Cf=u_Cf,
        tau=max(u_tau, 0.02 * tau),   # l'ajustement sous-estime souvent l'incertitude
        T_fin=s["T_C"],
    )
    stats, _ = tl.monte_carlo(calcul, nominal, sigma, n=cfg.get("n_monte_carlo", 20000))
    # Valeurs sans bruit (nominales) pour référence :
    nom = calcul(**{k: np.array([v]) for k, v in nominal.items()})
    return dict(run=run, d=d, mes=mes, tau=tau, T0fit=T0fit, rms=rms, stats=stats,
                nominal={k: float(v[0]) for k, v in nom.items()}, T_fin=T_fin_refr)


# --------------------------------------------------------------------------
# Sorties : tableau, CSV, figures
# --------------------------------------------------------------------------
LIGNES = [
    ("Eel", "E_el fournie [kJ]", 1e-3),
    ("E_bloc", "E stockée bloc [kJ]", 1e-3),
    ("E_fer", "E stockée fer [kJ]", 1e-3),
    ("Q_pertes", "Pertes Q [kJ]", 1e-3),
    ("eta_bloc", "Rendement stockage bloc [-]", 1.0),
    ("eta_ex", "Rendement exergétique bloc [-]", 1.0),
    ("S_gen", "S_gen chauffe [J/K]", 1.0),
    ("Ex_detruite", "Exergie détruite chauffe [kJ]", 1e-3),
    ("tau_min", "tau refroidissement [min]", 1.0),
    ("hA", "hA [W/K]", 1.0),
    ("S_gen_refr", "S_gen refroidissement [J/K]", 1.0),
]


def afficher(resultats, sortie):
    noms = [r["run"]["materiau"] for r in resultats]
    print(f"\n{'Grandeur':36s}" + "".join(f"{n:>22s}" for n in noms))
    print("-" * (36 + 22 * len(noms)))
    lignes_csv = ["grandeur," + ",".join(f"{n} (moy),{n} (ecart-type)" for n in noms)]
    for cle, lib, k in LIGNES:
        txt = f"{lib:36s}"
        csv = [lib]
        for r in resultats:
            mu, sd = r["stats"][cle]
            txt += f"{mu*k:14.3f} ± {sd*k:<6.3f}"
            csv += [f"{mu*k:.6g}", f"{sd*k:.6g}"]
        print(txt)
        lignes_csv.append(",".join(csv))
    txt = f"{'cp tabulé utilisé [J/kg/K]':36s}"
    for r in resultats:
        txt += f"{tl.MATERIAUX[r['run']['materiau']]['cp']:>22.0f}"
    print(txt)
    (sortie / "resultats.csv").write_text("\n".join(lignes_csv), encoding="utf-8")
    for r in resultats:
        if r["stats"]["Q_pertes"][0] < 0:
            print(f"ATTENTION {r['run']['materiau']} : pertes négatives, le bilan n'est pas fermé "
                  "(vérifier E_el, C_fer ou les températures).")


def figures(resultats, sortie):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for r in resultats:
        d, run = r["d"], r["run"]
        l, = ax[0].plot(d["t_s"] / 60, d["Tb_C"], label=run["materiau"])
        ax[0].plot(d["t_s"] / 60, d["Tplaque_C"], "--", color=l.get_color(), alpha=0.5)
        ax[0].axvline(run["t_off_s"] / 60, color=l.get_color(), lw=0.6, ls=":")
        t = d["t_s"]
        sel = (t >= run["t_retrait_s"]) & (d["Tb_C"] - r["mes"]["Tamb"] > 1)
        ax[1].semilogy(t[sel] - run["t_retrait_s"], d["Tb_C"][sel] - r["mes"]["Tamb"], ".", ms=2,
                       color=l.get_color(), label=f"{run['materiau']}  tau = {r['tau']/60:.0f} min")
        tt = np.linspace(0, t[sel][-1] - run["t_retrait_s"], 100)
        ax[1].semilogy(tt, (r["T0fit"] - r["mes"]["Tamb"]) * np.exp(-tt / r["tau"]), color=l.get_color())
    ax[0].set(xlabel="t [min]", ylabel="T [°C]", title="Chauffe puis refroidissement (pointillé : plaque du fer)")
    ax[1].set(xlabel="t depuis le retrait du fer [s]", ylabel="Tb - Tamb [K]", title="Refroidissement (échelle log)")
    ax[1].legend(fontsize=8)
    x = np.arange(len(resultats))
    for dec, cle, lib in [(-0.2, "eta_bloc", "énergie (1er principe)"), (0.2, "eta_ex", "exergie (2nd principe)")]:
        mu = [r["stats"][cle][0] for r in resultats]
        sd = [r["stats"][cle][1] for r in resultats]
        ax[2].bar(x + dec, mu, 0.4, yerr=sd, capsize=3, label=lib)
    ax[2].set_xticks(x, [r["run"]["materiau"] for r in resultats])
    ax[2].set(ylabel="rapport à l'énergie électrique [-]", title="Rendements de stockage (± 1 σ)")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(sortie / "analyse.png", dpi=150)


# --------------------------------------------------------------------------
def charger_config(chemin):
    chemin = Path(chemin)
    cfg = json.loads(chemin.read_text(encoding="utf-8"))
    cfg["_dossier"] = str(chemin.parent)
    return cfg


def main(argv):
    if len(argv) >= 2 and argv[1] == "--demo":
        import generer_donnees_demo as g
        chemin = g.generer(Path("demo"))
    elif len(argv) == 2:
        chemin = Path(argv[1])
    else:
        print(__doc__)
        return
    cfg = charger_config(chemin)
    sortie = Path(cfg["_dossier"])

    if "a_vide" in cfg["fer"]:
        Cf, u_Cf = calibrer_fer(cfg)
        print(f"C_fer (essai à vide) = {Cf:.0f} ± {u_Cf:.0f} J/K")
    else:
        Cf, u_Cf = cfg["fer"]["C_J_par_K"], cfg["fer"]["u_C_J_par_K"]
        print(f"C_fer (donnée)       = {Cf:.0f} ± {u_Cf:.0f} J/K")

    resultats = [analyser_essai(run, cfg, Cf, u_Cf) for run in cfg["essais"]]
    afficher(resultats, sortie)
    figures(resultats, sortie)
    print(f"\nFichiers écrits dans {sortie}/ : resultats.csv, analyse.png")


if __name__ == "__main__":
    main(sys.argv)
