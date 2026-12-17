"""CNN compartida, distancia euclídea y pérdida contrastiva."""

import torch
import torch.nn.functional as F
from torch import nn

from configuracion import DIMENSION, MARGEN, MODELOS


class Siamesa(nn.Module):
    def __init__(self):
        super().__init__()
        self.extractor = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 16, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, DIMENSION),
        )
        for capa in self.extractor:
            if isinstance(capa, (nn.Conv2d, nn.Linear)):
                if capa is self.extractor[-1]:
                    nn.init.xavier_uniform_(capa.weight)
                else:
                    nn.init.kaiming_normal_(capa.weight, nonlinearity="relu")
                nn.init.zeros_(capa.bias)

    def codificar(self, imagenes):
        return F.normalize(self.extractor(imagenes), p=2, dim=1)

    def forward(self, a, b):
        # Una única CNN. Las dos ramas contribuyen al gradiente de los mismos pesos.
        return self.codificar(a), self.codificar(b)


def distancia(a, b):
    return torch.linalg.vector_norm(a - b, dim=-1)


def contrastiva(d, y):
    """y=1 para dos escrituras del mismo carácter, y=0 para dos distintos."""
    return (y * d.square() + (1 - y) * F.relu(MARGEN - d).square()).mean()


def cargar(nombre):
    red = Siamesa()
    red.load_state_dict(
        torch.load(MODELOS / f"siamesa_{nombre}.pt", map_location="cpu", weights_only=True)
    )
    return red.eval()


@torch.inference_mode()
def representar(imagenes, red=None):
    if red is None:
        return imagenes.flatten(1)  # Intensidades [0,1] de la referencia por píxeles
    return torch.cat([red.codificar(lote) for lote in imagenes.split(256)])
