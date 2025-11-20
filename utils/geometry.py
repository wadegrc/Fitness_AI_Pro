import math

class Geometry:
    @staticmethod
    def calculate_angle(a: list, b: list, c: list) -> float:
        """
        Calculates the angle between three points (a, b, c) where b is the vertex.
        Points are expected to be [x, y] lists or tuples.
        """
        radians = math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0])
        angle = abs(radians * 180.0 / math.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle

class EMAFilter:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.last_val = None

    def filter(self, val: float) -> float:
        if self.last_val is None:
            result = val
        else:
            result = self.alpha * val + (1 - self.alpha) * self.last_val
        self.last_val = result
        return result
