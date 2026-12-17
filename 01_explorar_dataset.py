"""Descarga, control de calidad, particiones y dos figuras para el análisis."""

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import configuracion as c
from dataset import aumentar, leer, preparar_datos


def explorar():
    c.preparar()
    preparar_datos()
    train = leer("entrenamiento")
    nombres = {
        "Anglo-Saxon_Futhorc": "Runas",
        "Armenian": "Armenio",
        "Braille": "Braille",
        "Greek": "Griego",
        "Japanese_(hiragana)": "Hiragana",
        "Tifinagh": "Tifinag",
    }
    ejemplos = [a for a in nombres if a in train.alfabetos]
    fig, ejes = plt.subplots(len(ejemplos), 8, figsize=(11, 1.12 * len(ejemplos)), squeeze=False)
    for fila, nombre in zip(ejes, ejemplos):
        clases = train.alfabetos[nombre]
        for ax, clase in zip(fila, clases):
            ax.imshow(train.x[clase[0], 0], cmap="gray_r", interpolation="bilinear", vmin=0, vmax=1)
            ax.axis("off")
        fila[0].text(
            -0.2,
            0.5,
            nombres[nombre],
            ha="right",
            va="center",
            fontsize=13,
            color="#152e48",
            transform=fila[0].transAxes,
        )
    fig.subplots_adjust(left=0.17, right=0.995, bottom=0.02, top=0.98)
    fig.savefig(c.GRAFICAS / "alfabetos.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    imagen = train.x[train.alfabetos["Armenian"][0][0]][None]
    variantes = aumentar(imagen.repeat(4, 1, 1, 1), torch.Generator().manual_seed(c.SEMILLA))
    fig, ejes = plt.subplots(1, 5, figsize=(10, 2.2))
    for i, (ax, x) in enumerate(zip(ejes, torch.cat([imagen, variantes]))):
        ax.imshow(x[0], cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"Variante {i}" if i else "Original", color="#152e48")
        ax.axis("off")
    fig.savefig(c.GRAFICAS / "aumento.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    explorar()
