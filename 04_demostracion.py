"""Reproduce cinco episodios con pesos guardados y genera las figuras sin abrir ventanas."""

import csv
import json

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator

import configuracion as c
from dataset import leer
from modelo import cargar, distancia, representar

AZUL, VERDE, NARANJA, GRIS = "#183451", "#007569", "#bc510e", "#546a80"
CASOS = [401, 2, 1, 251, 501]  # Identificadores de episodios.csv


def filas(archivo):
    with (c.RESULTADOS / archivo).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numero(valor, decimales=3):
    return f"{valor:.{decimales}f}".replace(".", ",")


def guardar(fig, ruta):
    fig.savefig(ruta, bbox_inches="tight", dpi=190, pad_inches=0.15)
    plt.close(fig)


def ejes_limpios(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=GRIS, pad=6)
    ax.grid(axis="y", color="#dde6ed", linewidth=0.7)
    ax.set_axisbelow(True)


def graficas(nombre):
    historial = filas("historial.csv")
    fig, ejes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
    for ax, metodo, titulo in zip(ejes, c.METODOS[1:], c.NOMBRES[1:]):
        serie = [r for r in historial if r["metodo"] == metodo]
        epocas = [int(r["epoca"]) for r in serie]
        for clave, etiqueta, color, estilo in [
            ("entrenamiento", "Entrenamiento", AZUL, "-"),
            ("validacion", "Validación", VERDE, "--"),
        ]:
            valores = [float(r[clave]) for r in serie]
            ax.plot(epocas, valores, estilo, label=etiqueta, color=color, lw=2.2)
        mejor = np.argmin(valores)
        ax.scatter(
            epocas[mejor],
            valores[mejor],
            s=55,
            color=NARANJA,
            zorder=3,
            label=f"Mejor época ({epocas[mejor]})",
        )
        ax.set(xlabel="Época", xticks=[1, 5, 10, 15, 20], xlim=(0.5, 20.5), ylim=(0.08, 0.24))
        ax.set_title(titulo, loc="left", fontweight="bold", color=AZUL)
        ax.legend(frameon=False, fontsize=9)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: numero(x, 2)))
        ejes_limpios(ax)
    ejes[0].set_ylabel("Pérdida contrastiva")
    guardar(fig, c.GRAFICAS / "perdida.png")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    valores = [20] + [float(r["exactitud"]) * 100 for r in filas("metricas.csv")]
    for i, (valor, color) in enumerate(zip(valores, ["#bdc9d6", GRIS, AZUL, VERDE])):
        ax.barh(i, valor, color=color, height=0.57)
        ax.text(
            valor + 1.5,
            i,
            numero(valor, 1) + " %",
            va="center",
            weight="bold",
            color=AZUL,
            fontsize=12,
        )
    ax.set(
        yticks=range(4),
        yticklabels=["Azar teórico", *c.NOMBRES],
        xlim=(0, 100),
        xlabel="Aciertos con cinco opciones (%)",
    )
    ax.invert_yaxis()
    ejes_limpios(ax)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color="#dde6ed")
    guardar(fig, c.GRAFICAS / "exactitud.png")

    registros = filas("parejas.csv")
    umbral = next(float(r["umbral"]) for r in filas("metricas.csv") if r["metodo"] == nombre)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for etiqueta, texto, color in [
        ("1", "Mismo carácter", VERDE),
        ("0", "Caracteres distintos", AZUL),
    ]:
        valores = [float(r[nombre]) for r in registros if r["iguales"] == etiqueta]
        ax.hist(valores, bins=np.linspace(0, 2, 51), alpha=0.78, label=texto, color=color)
    ax.axvline(
        umbral, color=NARANJA, lw=2, ls="--", label=f"Umbral de validación ({numero(umbral)})"
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: numero(x, 1)))
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.set(xlabel="Distancia euclídea", ylabel="Número de parejas", xlim=(0, 2))
    ax.set_title(c.NOMBRES[c.METODOS.index(nombre)], loc="left", fontweight="bold", color=AZUL)
    ax.legend(frameon=False, fontsize=9)
    ejes_limpios(ax)
    guardar(fig, c.GRAFICAS / "distancias.png")


def ejemplos(nombre):
    red = cargar(nombre)
    # Guarda las seis imágenes de cada episodio para repetir la predicción sin cargar todo el test.
    registros = filas("episodios.csv")
    muestra = c.PREDICCIONES / "muestra.npz"
    if (c.DATOS / "test.npz").exists():
        datos = leer("test")
        indice = {ruta: i for i, ruta in enumerate(datos.rutas)}
        grupos = [[indice[registros[n - 1][k]] for k in ("consulta", *"ABCDE")] for n in CASOS]
        np.savez_compressed(muestra, ids=CASOS, imagenes=datos.x[torch.tensor(grupos)].numpy())
    with np.load(muestra, allow_pickle=False) as f:
        assert np.array_equal(f["ids"], CASOS)
        imagenes = torch.from_numpy(f["imagenes"])
    for n, lote in zip(CASOS, imagenes):
        fila = registros[n - 1]
        z = representar(lote, red)
        valores = distancia(z[0], z[1:]).numpy()
        pred = "ABCDE"[valores.argmin()]
        real = fila["correcta"]
        np.testing.assert_allclose(
            valores, [float(fila[f"{nombre}_{l}"]) for l in "ABCDE"], atol=2e-5
        )
        assert pred == fila[nombre]
        print(f"Episodio {n:04d} | {nombre} | predicción {pred} | correcta {real}")
        for revelar in (False, True):
            fig, ejes = plt.subplots(1, 6, figsize=(12, 2.85))
            for i, (ax, x, letra) in enumerate(zip(ejes, lote, ["Consulta", *"ABCDE"])):
                ax.imshow(x[0], cmap="gray_r", vmin=0, vmax=1, interpolation="bilinear")
                ax.axis("off")
                color = AZUL
                if revelar and letra == pred:
                    color = VERDE if pred == real else NARANJA
                ax.set_title(letra, color=color, fontsize=15, weight="bold", pad=10)
                if i and revelar:
                    estado = ""
                    if letra == pred:
                        estado = "Acierto" if pred == real else "Predicción"
                    elif letra == real:
                        estado = "Correcta"
                    ax.text(
                        0.5,
                        -0.05,
                        numero(valores[i - 1]),
                        ha="center",
                        va="top",
                        color=color,
                        weight="bold" if letra == pred else "normal",
                        transform=ax.transAxes,
                        fontsize=14,
                    )
                    ax.text(
                        0.5,
                        -0.28,
                        estado,
                        ha="center",
                        va="top",
                        color=color,
                        fontsize=12,
                        weight="bold",
                        transform=ax.transAxes,
                    )
            sufijo = "solucion" if revelar else "reto"
            guardar(fig, c.PREDICCIONES / f"{n:04d}_{sufijo}.png")


@torch.inference_mode()
def arquitectura(nombre):
    """Calcula los mapas de activación de dos muestras del mismo carácter armenio."""
    muestra = c.PREDICCIONES / "pareja_armenia.npz"
    if (c.DATOS / "entrenamiento.npz").exists():
        train = leer("entrenamiento")
        indices = train.alfabetos["Armenian"][0][:2]
        np.savez_compressed(
            muestra, x=train.x[indices].numpy(), rutas=[train.rutas[i] for i in indices]
        )
    with np.load(muestra, allow_pickle=False) as f:
        x = torch.from_numpy(f["x"])
        rutas = f["rutas"].tolist()
    red = cargar(nombre)
    bloque1 = red.extractor[:3](x)
    bloque2 = red.extractor[3:6](bloque1)
    z = red.codificar(x)
    d = distancia(z[0], z[1]).item()
    c.guardar_json(
        c.RESULTADOS / "arquitectura.json",
        {"modelo": nombre, "archivos": rutas, "vectores": z.tolist(), "distancia": d},
    )
    print(f"Pareja armenia de entrenamiento. Distancia entre vectores: {numero(d, 6)}")

    def mosaico(bloque, columnas):
        # La raíz cuadrada mejora el contraste de la figura sin cambiar la inferencia.
        mapas = (bloque / bloque.max().clamp_min(1e-8)).sqrt().numpy()
        return [
            np.block([list(m[j : j + columnas]) for j in range(0, len(m), columnas)]) for m in mapas
        ]

    fig, ejes = plt.subplots(2, 4, figsize=(11, 5))
    for j, (titulo, datos, paleta) in enumerate(
        [
            ("Entrada", x[:, 0], "gray_r"),
            ("Bloque CNN 1", mosaico(bloque1, 3), "Blues"),
            ("Bloque CNN 2", mosaico(bloque2, 4), "Greens"),
            ("Vector de 64 valores", z.view(2, 8, 8), "BrBG"),
        ]
    ):
        ejes[0, j].set_title(titulo, color=AZUL)
        limites = (-z.abs().max().item(), z.abs().max().item()) if j == 3 else (0, 1)
        for i in range(2):
            ejes[i, j].imshow(
                datos[i], interpolation="nearest", cmap=paleta, vmin=limites[0], vmax=limites[1]
            )
            ejes[i, j].axis("off")
    fig.text(
        0.5,
        0.015,
        f"Distancia euclídea entre las dos escrituras   {numero(d)}",
        ha="center",
        color=VERDE,
        fontsize=13,
    )
    guardar(fig, c.GRAFICAS / "arquitectura.png")


if __name__ == "__main__":
    c.preparar()
    nombre = json.loads((c.RESULTADOS / "validacion.json").read_text())["red_demostracion"]
    graficas(nombre)
    arquitectura(nombre)
    ejemplos(nombre)
