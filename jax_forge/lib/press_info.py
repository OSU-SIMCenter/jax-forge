class PressInfo:
    def __init__(self, name: str, width: int, height: int, direction: 'list[float]'):
        self.name = name
        self.width = width
        self.height = height
        self.direction = direction
    
    def get_dict(self) -> 'dict[str,object]':
        return {"Name": self.name, "Width": self.width, "Height": self.height}