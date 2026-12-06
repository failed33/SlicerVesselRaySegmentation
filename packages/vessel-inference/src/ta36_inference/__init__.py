"""Published TA36 foreground classes in network channel order."""

from typing import Literal

Mode = Literal["auto", "full-grid", "webgpu"]

LABELS = {
    name: index
    for index, name in enumerate(
        (
            "background",
            "BA",
            "R-P1P2",
            "L-P1P2",
            "R-ICA-C6-C7",
            "R-M1",
            "L-ICA-C6-C7",
            "L-M1",
            "R-Pcom",
            "L-Pcom",
            "Acom",
            "R-A1A2",
            "L-A1A2",
            "R-A3",
            "L-A3",
            "3rd-A2",
            "3rd-A3",
            "R-M2",
            "R-M3",
            "L-M2",
            "L-M3",
            "R-P3P4",
            "L-P3P4",
            "R-VA",
            "L-VA",
            "R-SCA",
            "L-SCA",
            "R-AICA",
            "L-AICA",
            "R-PICA",
            "L-PICA",
            "R-AChA",
            "L-AChA",
            "R-OA",
            "L-OA",
            "R-ICA-C1-C5",
            "L-ICA-C1-C5",
        )
    )
}
MEMBERS = ("resenc", "plain", "primus")
