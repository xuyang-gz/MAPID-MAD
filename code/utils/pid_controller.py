from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class PIDController:
    setpoint: float
    kp: float
    ki: float
    kd: float
    output_limits: Tuple[Optional[float], Optional[float]] = (-1.0, 1.0)
    integral_limits: Tuple[Optional[float], Optional[float]] = (-5.0, 5.0)
    integral: float = 0.0
    previous_error: Optional[float] = field(default=None, init=False)

    def update(self, measurement: float) -> float:
        error = self.setpoint - float(measurement)
        self.integral += error
        self.integral = self._clip(self.integral, self.integral_limits)

        derivative = 0.0
        if self.previous_error is not None:
            derivative = error - self.previous_error
        self.previous_error = error

        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return self._clip(output, self.output_limits)

    @staticmethod
    def _clip(value: float, limits: Tuple[Optional[float], Optional[float]]) -> float:
        low, high = limits
        if low is not None:
            value = max(low, value)
        if high is not None:
            value = min(high, value)
        return value
