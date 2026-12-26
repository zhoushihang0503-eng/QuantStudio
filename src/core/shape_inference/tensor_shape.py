from dataclasses import dataclass




@dataclass
class TensorShape:
    channels: int | None
    length: int | None
    height: int | None = None
    width: int | None = None