"""Fija los umbrales en validación. Compara los métodos con idénticas pruebas."""

import json

import numpy as np
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

import configuracion as c
from dataset import leer, pruebas_fijas
from modelo import cargar, distancia, representar


def medir(vectores, pares, episodios):
    indices, _ = pares
    d = distancia(vectores[indices[:, 0]], vectores[indices[:, 1]])
    consultas = vectores[episodios[:, 0]].unsqueeze(1)
    referencias = vectores[episodios[:, 1:6]]
    distancias = distancia(consultas, referencias)
    return d.numpy(), distancias.numpy()


def buscar_umbral(d, y):
    # La clase positiva corresponde a la distancia más pequeña.
    p, r, puntos = precision_recall_curve(y, -d)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(-puntos[f1.argmax()])


def main():
    c.preparar()
    entrenamiento = json.loads((c.RESULTADOS / "entrenamiento.json").read_text())
    val = leer("validacion")
    pv, ev = pruebas_fijas(val, "validacion")
    redes = {nombre: None if nombre == "pixeles" else cargar(nombre) for nombre in c.METODOS}
    umbrales, exactitudes = {}, {}
    for nombre, red in redes.items():
        d, dist = medir(representar(val.x, red), pv, ev)
        umbrales[nombre] = buscar_umbral(d, pv[1].numpy())
        exactitudes[nombre] = float(np.mean(dist.argmin(1) == ev[:, -1].numpy()))
    # La red usada en la demostración también se escoge sin acceder a test.
    elegida = max(c.METODOS[1:], key=exactitudes.get)
    c.guardar_json(
        c.RESULTADOS / "validacion.json",
        {"umbrales": umbrales, "exactitud_5_opciones": exactitudes, "red_demostracion": elegida},
    )

    test = leer("test")
    pares, episodios = pruebas_fijas(test, "test")
    y = pares[1].numpy().astype(int)
    correctas = episodios[:, -1].numpy()
    filas = [
        dict(
            id=i,
            consulta=test.rutas[q],
            **{letra: test.rutas[j] for letra, j in zip("ABCDE", refs)},
            correcta="ABCDE"[real],
        )
        for i, (q, *refs, real) in enumerate(episodios.tolist(), 1)
    ]
    verificaciones = [
        {"a": test.rutas[a], "b": test.rutas[b], "iguales": int(igual)}
        for (a, b), igual in zip(pares[0].tolist(), y)
    ]
    metricas = []
    for nombre, red in redes.items():
        d, dist = medir(representar(test.x, red), pares, episodios)
        pred = dist.argmin(1)
        aciertos = pred == correctas
        iguales = d <= umbrales[nombre]
        for fila, valores, indice in zip(filas, dist, pred):
            fila[nombre] = "ABCDE"[indice]
            for letra, valor in zip("ABCDE", valores):
                fila[f"{nombre}_{letra}"] = float(valor)
        for fila, valor in zip(verificaciones, d):
            fila[nombre] = float(valor)
        metricas.append(
            {
                "metodo": nombre,
                "aciertos": int(aciertos.sum()),
                "pruebas": len(pred),
                "exactitud": float(aciertos.mean()),
                "umbral": umbrales[nombre],
                "precision": precision_score(y, iguales),
                "recall": recall_score(y, iguales),
                "f1": f1_score(y, iguales),
                "segundos": entrenamiento.get(nombre, {}).get("segundos", ""),
            }
        )
        print(
            f"{nombre:12s} 5 opciones: {aciertos.sum()}/{len(pred)}   F1 parejas: {metricas[-1]['f1']:.4f}"
        )
    c.guardar_csv(c.RESULTADOS / "metricas.csv", metricas)
    c.guardar_csv(c.RESULTADOS / "episodios.csv", filas)
    c.guardar_csv(c.RESULTADOS / "parejas.csv", verificaciones)
    print(f"Red seleccionada por validación para la demostración: {elegida}")


if __name__ == "__main__":
    main()
