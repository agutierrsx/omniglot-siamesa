"""Entrena dos veces con idénticos pesos iniciales, parejas y criterio de parada."""

import platform
from time import perf_counter

import numpy as np
import torch

import configuracion as c
from dataset import aumentar, leer, parejas, pruebas_fijas
from modelo import Siamesa, contrastiva, distancia, representar


def entrenar(nombre, train, val, pares_val):
    torch.manual_seed(c.SEMILLA)
    rng = np.random.default_rng(c.SEMILLA)
    generador = torch.Generator().manual_seed(c.SEMILLA + 10)
    red = Siamesa()
    optimizador = torch.optim.Adam(red.parameters(), lr=c.TASA)
    indices_v, y_v = pares_val
    mejor, epoca_mejor = float("inf"), 0
    historial = []
    inicio = perf_counter()
    for epoca in range(1, c.EPOCAS + 1):
        red.train()
        indices, y = parejas(train, rng, entrenamiento=True)
        acumulada = 0.0
        for pares, etiquetas in zip(indices.split(c.LOTE), y.split(c.LOTE)):
            imagenes = train.x[pares.flatten()]
            if nombre == "aumentada":
                imagenes = aumentar(imagenes, generador)
            optimizador.zero_grad(set_to_none=True)
            a, b = red(imagenes[::2], imagenes[1::2])
            perdida = contrastiva(distancia(a, b), etiquetas)
            perdida.backward()
            optimizador.step()
            acumulada += perdida.item()
        red.eval()
        v = representar(val.x, red)
        d = distancia(v[indices_v[:, 0]], v[indices_v[:, 1]])
        error_val = contrastiva(d, y_v).item()
        error_train = acumulada / c.LOTES
        historial.append(
            {
                "metodo": nombre,
                "epoca": epoca,
                "entrenamiento": error_train,
                "validacion": error_val,
            }
        )
        print(
            f"{nombre:10s} {epoca:2d}  entrenamiento {error_train:.5f}  validación {error_val:.5f}",
            flush=True,
        )
        if error_val < mejor:
            mejor, epoca_mejor = error_val, epoca
            torch.save(red.state_dict(), c.MODELOS / f"siamesa_{nombre}.pt")
        if epoca - epoca_mejor >= c.PACIENCIA:
            break
    segundos = perf_counter() - inicio
    print(f"Se conserva la época {epoca_mejor}. Tiempo total: {segundos:.2f} s.")
    resumen = {
        "epocas": len(historial),
        "mejor_epoca": epoca_mejor,
        "perdida_validacion": mejor,
        "segundos": round(segundos, 3),
    }
    return resumen, historial


def main():
    c.preparar()
    train, val = leer("entrenamiento"), leer("validacion")
    pares_val, _ = pruebas_fijas(val, "validacion")
    resumen = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "dispositivo": "CPU",
        "hilos": c.HILOS,
        "semilla": c.SEMILLA,
        "parametros": sum(p.numel() for p in Siamesa().parameters()),
    }
    filas = []
    for nombre in c.METODOS[1:]:
        resumen[nombre], historial = entrenar(nombre, train, val, pares_val)
        filas.extend(historial)
        c.guardar_csv(c.RESULTADOS / "historial.csv", filas)
        c.guardar_json(c.RESULTADOS / "entrenamiento.json", resumen)


if __name__ == "__main__":
    main()
