"""Carga, partición por alfabeto y muestreo reproducible de Omniglot."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

import configuracion as c


@dataclass
class Datos:
    x: torch.Tensor  # [imagen, canal, alto, ancho]
    rutas: list[str]  # identificador estable para la auditoría
    alfabetos: dict[str, list]  # cada clase contiene los índices de sus imágenes


def preparar_datos():
    from torchvision.datasets import Omniglot

    for fondo in (True, False):
        Omniglot(c.DATOS, background=fondo, download=True)
    origen = c.DATOS / "omniglot-py"
    fondo, prueba = [
        sorted(p for p in (origen / f"images_{grupo}").iterdir() if p.is_dir())
        for grupo in ("background", "evaluation")
    ]
    assert len(fondo) == 30 and len(prueba) == 20
    np.random.default_rng(c.SEMILLA).shuffle(fondo)
    grupos = {"entrenamiento": sorted(fondo[5:]), "validacion": sorted(fondo[:5]), "test": prueba}
    assert len({p.name for grupo in grupos.values() for p in grupo}) == 50

    vistos, particiones, duplicados = {}, [], []
    for grupo, carpetas in grupos.items():
        imagenes, rutas = [], []
        for alfabeto in carpetas:
            inicio = len(rutas)
            clases = sorted(alfabeto.glob("character*"))
            for clase in clases:
                archivos = sorted(clase.glob("*.png"))
                assert len(archivos) == 20
                for archivo in archivos:
                    ruta = archivo.relative_to(origen).as_posix()
                    with Image.open(archivo) as im:
                        assert im.size == (105, 105)
                        tinta = ImageOps.invert(im.convert("L"))
                        reducida = tinta.resize((c.LADO, c.LADO), Image.Resampling.BILINEAR)
                    assert reducida.getbbox() is not None, ruta
                    huella = hashlib.sha256(reducida.tobytes()).digest()
                    if huella in vistos:
                        anterior = vistos[huella]
                        if Path(anterior).parent != Path(ruta).parent:
                            raise ValueError(f"Duplicado entre clases: {anterior} y {ruta}")
                        duplicados.append({"conservada": anterior, "excluida": ruta})
                        continue
                    vistos[huella] = ruta
                    imagenes.append(np.asarray(reducida))
                    rutas.append(ruta)
            particiones.append(
                {
                    "grupo": grupo,
                    "alfabeto": alfabeto.name,
                    "clases": len(clases),
                    "originales": 20 * len(clases),
                    "utilizables": len(rutas) - inicio,
                }
            )
        np.savez(c.DATOS / f"{grupo}.npz", x=np.stack(imagenes), rutas=rutas)
        print(f"{grupo}: {len(carpetas)} alfabetos, {len(rutas)} imágenes utilizables.")
    c.guardar_csv(c.RESULTADOS / "particiones.csv", particiones)
    c.guardar_json(c.RESULTADOS / "duplicados.json", duplicados)


def leer(grupo):
    archivo = c.DATOS / f"{grupo}.npz"
    if not archivo.exists():
        raise FileNotFoundError("Ejecuta primero 01_explorar_dataset.py")
    with np.load(archivo, allow_pickle=False) as datos:
        x = torch.from_numpy(datos["x"]).unsqueeze(1).float() / 255
        rutas = datos["rutas"].tolist()
    indice = {}
    for i, ruta in enumerate(rutas):
        _, alfabeto, clase, _ = ruta.split("/")
        indice.setdefault(alfabeto, {}).setdefault(clase, []).append(i)
    return Datos(x, rutas, {a: list(clases.values()) for a, clases in indice.items()})


def parejas(datos, rng, entrenamiento=False):
    """Mismo alfabeto en cada par. Las dos etiquetas tienen igual frecuencia."""
    grupos = list(datos.alfabetos.values())
    if entrenamiento:
        # Cada lote empieza con 32 pares de cada tipo. Se barajan dentro del lote.
        etiquetas = np.tile(np.arange(c.LOTE) % 2, (c.LOTES, 1))
        etiquetas = rng.permuted(etiquetas, axis=1).ravel()
        alfabetos = rng.integers(len(grupos), size=len(etiquetas))
    else:
        alfabetos = np.repeat(np.arange(len(grupos)), c.PARES_POR_ALFABETO)
        etiquetas = np.arange(len(alfabetos)) % 2
    indices = []
    for alfabeto, iguales in zip(alfabetos, etiquetas):
        clases = grupos[alfabeto]
        i = rng.integers(len(clases))
        if iguales:
            a, b = rng.choice(clases[i], 2, replace=False)
        else:
            j = (i + rng.integers(1, len(clases))) % len(clases)
            a, b = rng.choice(clases[i]), rng.choice(clases[j])
        indices.append((a, b))
    return torch.tensor(indices, dtype=torch.long), torch.tensor(etiquetas, dtype=torch.float32)


def episodios(datos, rng):
    """Una consulta y cinco clases del mismo alfabeto. Una referencia por clase."""
    filas = []
    for clases in datos.alfabetos.values():
        for _ in range(c.EPISODIOS_POR_ALFABETO):
            ids = rng.choice(len(clases), 5, replace=False)
            objetivo = rng.integers(5)
            referencias = [rng.choice(clases[i]) for i in ids]
            consulta = rng.choice([i for i in clases[ids[objetivo]] if i != referencias[objetivo]])
            filas.append([consulta, *referencias, objetivo])
    return torch.tensor(filas, dtype=torch.long)


def pruebas_fijas(datos, grupo):
    semilla = {"validacion": c.SEMILLA + 1, "test": c.SEMILLA + 2}[grupo]
    rng = np.random.default_rng(semilla)
    return parejas(datos, rng), episodios(datos, rng)


def aumentar(x, generador):
    """Afín independiente por imagen. La cuadrícula aplica la transformación inversa."""
    n = len(x)
    r = torch.rand((4, n), generator=generador) * 2 - 1
    angulo = r[0] * math.radians(10)
    escala = 1 + 0.1 * r[1]
    cos, sen = angulo.cos() / escala, angulo.sin() / escala
    # grid_sample usa coordenadas [-1,1]. Un 10 % del ancho equivale a 0,2.
    dx, dy = 0.2 * r[2], 0.2 * r[3]
    matriz = torch.stack([cos, sen, -cos * dx - sen * dy, -sen, cos, sen * dx - cos * dy], dim=1)
    rejilla = F.affine_grid(matriz.view(n, 2, 3), x.shape, align_corners=False)
    return F.grid_sample(x, rejilla, mode="bilinear", padding_mode="zeros", align_corners=False)
