"""Set logo of Pokémon reverse holos (contract pokemon-set-logo-v1).

From EX Team Rocket Returns (ex7) to EX Power Keepers (ex16) every reverse holo has the set's logo
printed over the lower right of the artwork; the normal and the holo version of the same card do not.
Unlike the shine of the foil, the logo does not depend on the light, so it settles the finish of these
sets. A small network looks at that corner only and answers "logo" or "no logo", whichever set it is.

The logo is found at FOUND, ruled out at ABSENT and otherwise left open. ABSENT is strict because it
hides the reverse holo's price: a logo that is blurred, covered or outside a wrongly framed card has to
stay open. web/src/recognition/set-logo.ts reads with the same region, input and limits.
"""
import re

import cv2
import numpy as np

SETS = tuple(f'ex{i}' for i in range(7, 17))
CARD = (630, 880)
REGION = (225, 320, 405, 150)  # x, y, width, height on CARD
INPUT = (162, 60)
FOUND, ABSENT = 0.9, 0.03


def carries(card_id: str, name: str) -> bool:
    """Whether the card's reverse holo has the logo in REGION. Energies carry it further down, so they are never read."""
    return card_id.rsplit('-', 1)[0] in SETS and not re.search(r'Energy( (FF|GL|WP))?$', name)


def region(card: np.ndarray) -> np.ndarray:
    """The looked-at corner of a straightened card image, in the scale of CARD."""
    x, y, w, h = REGION
    return cv2.resize(card, CARD, interpolation=cv2.INTER_AREA)[y:y + h, x:x + w]


def model_input(part: np.ndarray) -> np.ndarray:
    """RGB 0..255, height x width x 3."""
    return cv2.resize(part, INPUT, interpolation=cv2.INTER_AREA).astype(np.float32)


def decide(probability: float) -> bool | None:
    """Whether the card is a reverse holo; None stays open."""
    return True if probability >= FOUND else False if probability <= ABSENT else None


def network():
    """The classifier; takes model_input batches and returns logits."""
    import torch
    from torch import nn

    def conv(i, o, stride=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

    class LogoNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(conv(3, 16), conv(16, 24, 2), conv(24, 32), conv(32, 48, 2), conv(48, 64), conv(64, 96, 2), conv(96, 96))
            self.h = nn.Sequential(nn.Dropout(.2), nn.Linear(192, 1))

        def forward(self, image):
            x = image.permute(0, 3, 1, 2)
            mean = x.mean((2, 3), keepdim=True)
            x = (x - mean) / ((x - mean).pow(2).mean((1, 2, 3), keepdim=True) + 25).sqrt()
            f = self.f(x)
            return self.h(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))[:, 0]

    return LogoNet()
