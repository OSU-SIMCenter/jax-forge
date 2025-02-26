from dataclasses import dataclass


@dataclass
class PressInfo:
    name: str
    width: int
    height: int
    direction: "list[float]"

    def get_dict(self) -> "dict[str,object]":
        return {"Name": self.name, "Width": self.width, "Height": self.height}
