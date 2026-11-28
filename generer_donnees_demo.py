"""generer_donnees_demo.py : fabrique des mesures SIMULÉES pour tester analyse.py.

Les « vraies » valeurs (cp, pertes) diffèrent volontairement des valeurs nominales,
et on ajoute du bruit et de la quantification (sonde 0,25 °C, wattmètre 0,01 Wh).
Ce ne sont PAS des résultats expérimentaux : ne jamais les mettre dans le rapport.
"""
import json
from pathlib import Path

import numpy as np

import thermo_lib as tl

DIMS = (100.0, 25.0, 15.0)
P_FER, C_FER, G, H_F, H_B = 48.0, 165.0, 4.5, 0.15, 0.07
FACTEUR_CP = {"Aluminium": 1.03, "Cuivre": 0.99, "Acier": 1.04, "Brique": 0.94}


def _essai(rng, nom, Cb, dossier, fichier, t_attente=150.0, Tb_cible=100.0):
    s = tl.simuler(P_FER, C_FER, Cb, G, H_F, H_B, T_amb=21.0, Tb_cible=Tb_cible,
                   t_attente=t_attente, t_fin=2400.0, dt=0.1)
    pas = 50  # un point toutes les 5 s
    t = s["t"][::pas]
    q = lambda x, r: np.round(x / r) * r
    Tb = q(s["Tb"][::pas] + rng.normal(0, 0.3, t.size), 0.25)
    Tp = q(s["Tp"][::pas] + rng.normal(0, 0.3, t.size), 0.25)
    Ta = q(21.0 + rng.normal(0, 0.15, t.size), 0.25)
    E = q(s["E"][::pas] / 3600.0, 0.01)
    # le wattmètre est lu toutes les 30 s et à t_off ; ailleurs la cellule reste vide
    lu = (t % 30 == 0) | (np.abs(t - np.round(s["t_off"] / 5) * 5) < 1e-9)
    with open(Path(dossier) / fichier, "w", encoding="utf-8") as f:
        f.write("t_s,Tb_C,Tplaque_C,Tamb_C,E_Wh\n")
        for i in range(t.size):
            e = f"{E[i]:.2f}" if lu[i] else ""
            f.write(f"{t[i]:.0f},{Tb[i]:.2f},{Tp[i]:.2f},{Ta[i]:.2f},{e}\n")
    return round(s["t_off"] / 5) * 5, round(s["t_ret"] / 5) * 5


def generer(dossier):
    dossier = Path(dossier)
    dossier.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)

    # Essai à vide : plaques fermées l'une sur l'autre, sans bloc (C_b minuscule, G grand)
    t_off, t_ret = _essai(rng, "vide", 1.0, dossier, "a_vide.csv", t_attente=60.0, Tb_cible=95.0)
    cfg = {
        "incertitudes": {"T_C": 1.0, "m_g": 0.1, "E_rel": 0.02, "E_res_Wh": 0.01},
        "n_monte_carlo": 20000,
        "fer": {"a_vide": {"fichier": "a_vide.csv", "dT_cal": 40}},
        "essais": [],
    }
    for nom, p in tl.MATERIAUX.items():
        m = tl.masse_bloc(nom, DIMS)
        Cb = m * p["cp"] * FACTEUR_CP[nom]
        fichier = f"{nom.lower()}.csv"
        t_off, t_ret = _essai(rng, nom, Cb, dossier, fichier)
        cfg["essais"].append({
            "materiau": nom, "fichier": fichier,
            "masse_g": round(m * 1e3 + rng.normal(0, 0.05), 2),
            "t_off_s": t_off, "t_retrait_s": t_ret, "t_fin_s": 2400,
        })
    chemin = dossier / "config.json"
    chemin.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return chemin


if __name__ == "__main__":
    print("Config écrite :", generer(Path("demo")))
