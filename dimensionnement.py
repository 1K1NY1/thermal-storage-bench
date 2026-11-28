"""dimensionnement.py : dimensionnement de l'expérience AVANT de la monter.

Répond à : quelle masse par matériau, quelle énergie, combien de temps de chauffe,
quelle résolution faut-il au wattmètre, et le modèle à température uniforme
est-il valable ?

Usage :
    python dimensionnement.py                      # valeurs par défaut
    python dimensionnement.py --P 45 --Cf 180 --G 4 --cible 90
Les valeurs par défaut (P, C_f, G, h_f, h_b) sont des ESTIMATIONS : remplacez-les
par la puissance lue sur l'étiquette du fer et par vos mesures (essai à vide).
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import thermo_lib as tl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--P", type=float, default=50.0, help="puissance nominale du fer [W] (étiquette)")
    ap.add_argument("--Cf", type=float, default=150.0, help="capacité thermique des plaques du fer [J/K]")
    ap.add_argument("--G", type=float, default=5.0, help="conductance plaque-bloc [W/K]")
    ap.add_argument("--hf", type=float, default=0.12, help="pertes du fer vers l'ambiance [W/K]")
    ap.add_argument("--hb", type=float, default=0.08, help="pertes du bloc seul vers l'ambiance [W/K]")
    ap.add_argument("--Tamb", type=float, default=20.0)
    ap.add_argument("--Tset", type=float, default=200.0, help="consigne du thermostat [°C]")
    ap.add_argument("--cible", type=float, default=100.0, help="température cible du bloc [°C]")
    ap.add_argument("--dims", type=float, nargs=3, default=[100.0, 25.0, 15.0],
                    metavar=("L", "l", "e"), help="dimensions du bloc [mm]")
    ap.add_argument("--sortie", default="dimensionnement.png")
    a = ap.parse_args()

    print(f"Fer : P = {a.P:.0f} W, C_f = {a.Cf:.0f} J/K, thermostat {a.Tset:.0f} °C")
    print(f"Bloc : {a.dims[0]:.0f} x {a.dims[1]:.0f} x {a.dims[2]:.0f} mm, de {a.Tamb:.0f} à {a.cible:.0f} °C\n")
    ent = f"{'Matériau':10s} {'m [g]':>7s} {'C_b [J/K]':>10s} {'E_bloc [kJ]':>12s} {'t_min [s]':>10s} " \
          f"{'t_off [s]':>10s} {'E_el [Wh]':>10s} {'Bi':>8s} {'t_diff [s]':>11s} {'tau_refr [min]':>15s}"
    print(ent)
    print("-" * len(ent))

    e_min_wh = np.inf
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for nom, p in tl.MATERIAUX.items():
        m = tl.masse_bloc(nom, a.dims)
        Cb = m * p["cp"]
        Eb = Cb * (a.cible - a.Tamb)
        t_min = (Eb + a.Cf * (a.cible - a.Tamb)) / a.P          # sans aucune perte
        s = tl.simuler(a.P, a.Cf, Cb, a.G, a.hf, a.hb, T_amb=a.Tamb, T_set=a.Tset,
                       Tb_cible=a.cible, dt=0.1)
        E_wh = np.interp(s["t_off"], s["t"], s["E"]) / 3600.0
        e_min_wh = min(e_min_wh, E_wh)
        # Biot pour un refroidissement en convection naturelle (h ≈ 10 W/m²/K) :
        bi = tl.biot(10.0, nom, a.dims)
        t_diff = tl.temps_diffusion(nom, a.dims[2])
        tau = Cb / a.hb / 60.0
        print(f"{nom:10s} {m*1e3:7.0f} {Cb:10.0f} {Eb/1e3:12.1f} {t_min:10.0f} "
              f"{s['t_off']:10.0f} {E_wh:10.2f} {bi:8.4f} {t_diff:11.0f} {tau:15.0f}")
        ax[0].plot(s["t"] / 60, s["Tb"], label=nom)
        ax[1].plot(s["t"] / 60, s["Tp"], label=nom)

    for x, titre in zip(ax, ["Température du bloc", "Température des plaques du fer"]):
        x.set_xlabel("t [min]")
        x.set_ylabel("T [°C]")
        x.set_title(titre)
        x.set_xlim(0, 40)
        x.grid(alpha=0.3)
        x.legend()
    fig.tight_layout()
    fig.savefig(a.sortie, dpi=150)
    print(f"\nFigure : {a.sortie}")
    print("\nLecture :")
    print(" - t_min  : durée de chauffe sans aucune perte (borne inférieure).")
    print(" - t_off  : durée simulée avec pertes, inertie du fer et résistance de contact.")
    print(f" - E_el   : énergie à mesurer. Pour que la lecture du wattmètre pèse moins de 2 %,")
    print(f"            sa résolution doit être <= {0.02 * e_min_wh:.2f} Wh (un compteur à 1 Wh ne convient pas).")
    print(" - Bi<0,1 : modèle à température uniforme acceptable pour le refroidissement dans l'air.")
    print(" - t_diff : si t_diff est comparable à t_off, le bloc n'est pas uniforme en chauffe")
    print("            (cas de la brique) : placez la sonde au centre et interprétez avec prudence.")


if __name__ == "__main__":
    main()
