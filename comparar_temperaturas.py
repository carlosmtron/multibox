"""Compara la temperatura inferida de la radiación LW de CERES con el modelo MEP."""

from pathlib import Path

import numpy as np
import xarray as xr


def comparar_temperaturas(ceres, mep):
    """Infiere temperaturas en ºC y calcula la discrepancia relativa en Kelvin."""
    # Modelo lineal de Budyko-Sellers: LW = a + b T, con T en Kelvin.
    b = 1.9
    a = 208.0 - b * 273.15
    lw = ceres.toa_lw_all_mon.mean(dim="time")
    temperatura = (lw - a) / b - 273.15
    zonal = temperatura.mean(dim="lon")

    if (mep.ndim != 2 or mep.shape != (zonal.size, 2)
            or not np.allclose(mep[:, 0], zonal.lat)):
        raise ValueError("Se esperan dos columnas MEP con las mismas latitudes y orden que CERES.")

    mep_kelvin = mep[:, 1] + 273.15
    ceres_kelvin = zonal + 273.15
    return xr.Dataset({
        "lw": lw,
        "temperatura": temperatura,
        "temperatura_zonal": zonal,
        "discrepancia": np.abs(ceres_kelvin - mep_kelvin) / ceres_kelvin * 100,
    })


def main():
    import matplotlib.pyplot as plt
    import mapas

    mep = np.loadtxt("data/temperaturasMEP.dat", ndmin=2)
    with xr.open_dataset("data/CERES_EBAF-TOA_Ed4.2_Subset_200003-202310-global.nc") as ceres:
        datos = comparar_temperaturas(ceres, mep)

    Path("img").mkdir(exist_ok=True)
    mapas.configurar_graficos_ceres()
    ticks = [-90, -60, -30, 0, 30, 60, 90]

    fig, axes, _ = mapas.make_map(datos.lw)
    fig.suptitle("Radiación LW emitida en TOA", fontsize=16)
    axes[1].set_xlabel("Radiación emitida [W/m²]")
    plt.show()

    fig, axes, _ = mapas.make_map(datos.temperatura, plt.cm.coolwarm)
    fig.suptitle("Temperatura inferida", fontsize=16)
    axes[1].set_xlabel(r"T [$^\circ$C]")
    plt.show()

    plt.figure()
    plt.plot(mep[:, 0], mep[:, 1], marker="o", ls="", label="MEP", markersize=4)
    plt.plot(datos.lat, datos.temperatura_zonal, label="CERES 2000-2023")
    plt.xticks(ticks)
    plt.grid(which="major")
    plt.grid(which="minor", color="#EEEEEE", linestyle=":", linewidth=0.5)
    plt.minorticks_on()
    plt.legend(fontsize=10)
    plt.xlabel(r"Latitud [$^\circ$]", fontsize=16)
    plt.ylabel("Temperatura [ºC]", fontsize=16)
    plt.tight_layout()
    plt.savefig("img/temperaturas_comp_CERES.pdf")
    plt.show()

    plt.figure()
    plt.plot(datos.lat, datos.discrepancia)
    plt.xticks(ticks)
    plt.grid(which="major")
    plt.grid(which="minor", color="#EEEEEE", linestyle=":", linewidth=0.5)
    plt.minorticks_on()
    plt.xlabel(r"Latitud [$^\circ$]", fontsize=16)
    plt.ylabel(r"Discrepancia relativa [$\%$]", fontsize=16)
    plt.tight_layout()
    plt.savefig("img/discrepanciarelativa.pdf")
    plt.show()


if __name__ == "__main__":
    main()
