"""Pruebas de la red, las particiones de Omniglot y las métricas."""

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import configuracion as c
from dataset import leer, parejas
from modelo import Siamesa, cargar, contrastiva, distancia


def leer_csv(nombre):
    with (c.RESULTADOS / nombre).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Pruebas(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c.preparar()

    def test_dimensiones_y_pesos(self):
        for modelo in (Siamesa(), cargar("base"), cargar("aumentada")):
            self.assertEqual(sum(p.numel() for p in modelo.parameters()), 112376)
            x = torch.rand(3, 1, 28, 28)
            a, b = modelo(x, x.clone())
            self.assertEqual(tuple(a.shape), (3, 64))
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(a.norm(dim=1), torch.ones(3))
            torch.testing.assert_close(distancia(a, b), torch.zeros(3))

    def test_contrastiva(self):
        d = torch.tensor([0.2, 0.3, 1.3])
        y = torch.tensor([1.0, 0.0, 0.0])
        self.assertAlmostEqual(contrastiva(d, y).item(), (0.2**2 + 0.7**2) / 3)

    def test_particiones(self):
        p = leer_csv("particiones.csv")
        self.assertEqual(len({f["alfabeto"] for f in p}), 50)
        self.assertEqual(
            Counter(f["grupo"] for f in p), {"entrenamiento": 25, "validacion": 5, "test": 20}
        )
        self.assertEqual(sum(int(f["clases"]) for f in p), 1623)
        self.assertEqual(sum(int(f["originales"]) for f in p), 32460)
        self.assertEqual(sum(int(f["utilizables"]) for f in p), 32459)

    @unittest.skipUnless((c.DATOS / "entrenamiento.npz").exists(), "Requiere ejecutar 01")
    def test_lotes_y_etiquetas(self):
        datos = leer("entrenamiento")
        indices, y = parejas(datos, np.random.default_rng(c.SEMILLA), entrenamiento=True)
        self.assertTrue(torch.all(y.view(-1, c.LOTE).sum(1) == c.LOTE / 2))
        for (i, j), etiqueta in zip(indices.tolist(), y.tolist()):
            a, b = Path(datos.rutas[i]), Path(datos.rutas[j])
            self.assertNotEqual(a, b)
            self.assertEqual(a.parent == b.parent, bool(etiqueta))
            self.assertEqual(a.parents[1], b.parents[1])

    def test_episodios_y_metricas(self):
        episodios = leer_csv("episodios.csv")
        verificaciones = leer_csv("parejas.csv")
        resultados = leer_csv("metricas.csv")
        self.assertEqual(len(episodios), 1000)
        self.assertEqual(len(verificaciones), 8000)
        self.assertEqual(sum(int(r["iguales"]) for r in verificaciones), 4000)
        alfabetos = {p["alfabeto"] for p in leer_csv("particiones.csv") if p["grupo"] == "test"}
        frecuencias = Counter()
        for fila in episodios:
            q = Path(fila["consulta"])
            frecuencias[q.parts[1]] += 1
            refs = [Path(fila[l]) for l in "ABCDE"]
            self.assertNotIn(q, refs)
            self.assertEqual({q.parts[1]}, {a.parts[1] for a in refs})
            self.assertEqual(len({a.parent for a in refs}), 5)
            self.assertEqual(q.parent, Path(fila[fila["correcta"]]).parent)
        self.assertEqual(frecuencias, {a: 50 for a in alfabetos})
        for fila in verificaciones:
            a, b = Path(fila["a"]), Path(fila["b"])
            self.assertIn(a.parts[1], alfabetos)
            self.assertEqual(a.parts[1], b.parts[1])
            self.assertNotEqual(a, b)
            self.assertEqual(a.parent == b.parent, bool(int(fila["iguales"])))
        validacion = json.loads((c.RESULTADOS / "validacion.json").read_text())
        for fila in resultados:
            nombre = fila["metodo"]
            umbral = float(fila["umbral"])
            self.assertEqual(umbral, validacion["umbrales"][nombre])
            aciertos = 0
            for r in episodios:
                pred = min("ABCDE", key=lambda l: float(r[nombre + "_" + l]))
                self.assertEqual(pred, r[nombre])
                aciertos += int(pred == r["correcta"])
            self.assertEqual(aciertos, int(fila["aciertos"]))
            self.assertAlmostEqual(aciertos / len(episodios), float(fila["exactitud"]))
            predichas = [v for v in verificaciones if float(v[nombre]) <= umbral]
            vp = sum(int(v["iguales"]) for v in predichas)
            self.assertAlmostEqual(vp / len(predichas), float(fila["precision"]))
            self.assertAlmostEqual(vp / 4000, float(fila["recall"]))
            self.assertAlmostEqual(2 * vp / (len(predichas) + 4000), float(fila["f1"]))


if __name__ == "__main__":
    unittest.main()
