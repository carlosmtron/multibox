"""Pruebas con datos pequeños, sin archivos satelitales ni gráficos."""

import unittest

import numpy as np
import xarray as xr

from mapa_albedo import calcular_albedo
from comparar_temperaturas import comparar_temperaturas


def datos_ceres(**variables):
    return xr.Dataset(
        {nombre: (("time", "lat", "lon"), datos) for nombre, datos in variables.items()},
        coords={"time": [0, 1], "lat": [-45, 45], "lon": [-90, 90]},
    )


class PruebasCERES(unittest.TestCase):
    def test_albedo_zonal_es_el_cociente_de_los_flujos_medios(self):
        ceres = datos_ceres(
            toa_sw_all_mon=[[[1, 3], [2, 4]], [[4, 6], [8, np.nan]]],
            solar_mon=[[[10, 20], [5, 15]], [[30, 40], [10, 30]]],
        )
        resultado = calcular_albedo(ceres)

        # Con un dato faltante importa promediar primero en longitud.
        np.testing.assert_allclose(resultado.sw_neta, [21.5, 9.5])
        np.testing.assert_allclose(resultado.albedo_zonal, [3.5 / 25, 5.5 / 15])
        np.testing.assert_allclose(
            resultado.albedo, [[2.5 / 20, 4.5 / 30], [5 / 7.5, 4 / 22.5]]
        )

    def test_temperatura_en_celsius_y_discrepancia_en_kelvin(self):
        lw = np.array([[198.5, 217.5], [227, 246]])
        ceres = datos_ceres(toa_lw_all_mon=np.stack([lw - 1, lw + 1]))
        mep = np.array([[-45, -1], [45, 17]])
        resultado = comparar_temperaturas(ceres, mep)

        np.testing.assert_allclose(resultado.temperatura, [[-5, 5], [10, 20]], atol=1e-12)
        np.testing.assert_allclose(resultado.temperatura_zonal, [0, 15], atol=1e-12)
        np.testing.assert_allclose(
            resultado.discrepancia, [100 / 273.15, 200 / 288.15]
        )

    def test_latitudes_incompatibles(self):
        ceres = datos_ceres(toa_lw_all_mon=np.ones((2, 2, 2)))
        with self.assertRaisesRegex(ValueError, "latitudes"):
            comparar_temperaturas(ceres, np.array([[45, 17], [-45, -1]]))
