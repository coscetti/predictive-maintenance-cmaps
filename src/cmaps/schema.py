from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class CMapsSchema:
    n_settings: int
    n_sensors: int

    @property
    def id_cols(self) -> List[str]:
        return ["unit_id", "cycle"]

    @property
    def setting_cols(self) -> List[str]:
        return [f"setting_{i}" for i in range(1, self.n_settings + 1)]

    @property
    def sensor_cols(self) -> List[str]:
        return [f"s_{i}" for i in range(1, self.n_sensors + 1)]

    @property
    def all_cols(self) -> List[str]:
        return self.id_cols + self.setting_cols + self.sensor_cols