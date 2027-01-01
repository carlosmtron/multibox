"""
Este script calcula el albedo a partir de los datos de radiación incidente y reflejada de CERES.

Autor: Carlos Silva
csilva@fceia.unr.edu.ar
Febrero 2024
"""

from pathlib import Path

import numpy as np
import xarray as xr


def calcular_albedo(ceres):
    """Obtiene perfiles zonales y mapas a partir de los flujos globales de onda corta."""
    sw = ceres[["toa_sw_all_mon", "solar_mon"]]
    # El producto zonal original ya promediaba en longitud para cada mes.
    zonal = sw.mean(dim="lon").mean(dim="time")
    mapa = sw.mean(dim="time")

    # El albedo zonal es el cociente de los promedios de los dos flujos.
    return xr.Dataset({
        "sw_neta": zonal.solar_mon - zonal.toa_sw_all_mon,
        "albedo_zonal": zonal.toa_sw_all_mon / zonal.solar_mon,
        "reflejada": mapa.toa_sw_all_mon,
        "incidente": mapa.solar_mon,
        "albedo": mapa.toa_sw_all_mon / mapa.solar_mon,
    })


def main():
    import matplotlib.pyplot as plt
    import mapas

    with xr.open_dataset("data/CERES_EBAF-TOA_Ed4.2_Subset_200003-202310-global.nc") as ceres:
        datos = calcular_albedo(ceres)

    latitudes = datos.lat
    np.savetxt("data/latitudes-new.dat", np.column_stack((latitudes, datos.albedo_zonal)))

    Path("img").mkdir(exist_ok=True)
    mapas.configurar_graficos_ceres()
    ticks = [-90, -60, -30, 0, 30, 60, 90]

    plt.figure()
    plt.plot(latitudes, datos.sw_neta)
    plt.xticks(ticks)
    plt.grid()
    plt.xlabel(r"Latitud [$^\circ$]", fontsize=16)
    plt.ylabel("SWR [W/m²]", fontsize=16)
    plt.tight_layout()
    plt.savefig("img/SW_neto.pdf")
    plt.show()

    plt.figure()
    plt.plot(latitudes, datos.albedo_zonal)
    plt.xticks(ticks)
    plt.grid()
    plt.xlabel("Latitud [º]", fontsize=16)
    plt.ylabel("albedo", fontsize=16)
    plt.show()

    fig, axes, _ = mapas.make_map(datos.reflejada)
    fig.suptitle("Radiación SW reflejada en TOA", fontsize=16)
    axes[1].set_xlabel("Radiación reflejada [W/m²]")
    plt.show()

    fig, axes, _ = mapas.make_map(datos.incidente)
    fig.suptitle("Radiación SW incidente en TOA", fontsize=16)
    axes[1].set_xlabel("Radiación incidente [W/m²]")
    plt.show()

    fig, axes, _ = mapas.make_map(datos.albedo, plt.cm.Blues)
    plt.tight_layout()
    axes[1].set_xlabel("Albedo", fontsize=16)
    axes[1].set_ylabel(r"Latitud [$^\circ$]", fontsize=16)
    plt.savefig("img/albedo.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
