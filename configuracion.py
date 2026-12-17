"""Rutas, hiperparámetros y semilla del experimento."""

import csv
import json
from pathlib import Path

import torch

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "datos"
MODELOS = RAIZ / "modelos"
RESULTADOS = RAIZ / "resultados"
GRAFICAS = RESULTADOS / "graficas"
PREDICCIONES = RESULTADOS / "predicciones"

SEMILLA = 42
LADO = 28
DIMENSION = 64
MARGEN = 1.0
TASA = 0.001
LOTE = 64
LOTES = 100
EPOCAS = 20
PACIENCIA = 4
HILOS = 4
METODOS = ("pixeles", "base", "aumentada")
NOMBRES = ("Píxeles", "Siamesa base", "Siamesa con aumento")
EPISODIOS_POR_ALFABETO = 50
PARES_POR_ALFABETO = 400


def preparar():
    for carpeta in (DATOS, MODELOS, GRAFICAS, PREDICCIONES):
        carpeta.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(HILOS)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEMILLA)


def guardar_csv(ruta, filas):
    with ruta.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=filas[0].keys())
        escritor.writeheader()
        escritor.writerows(filas)


def guardar_json(ruta, datos):
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
