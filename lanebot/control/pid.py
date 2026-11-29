"""Generic PID controller with anti-windup and filtered derivative."""
from __future__ import annotations


class PID:
    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0,
                 i_limit: float = 1.0, out_min: float = -1.0, out_max: float = 1.0,
                 d_alpha: float = 0.5):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.i_limit = i_limit
        self.out_min, self.out_max = out_min, out_max
        self.d_alpha = d_alpha          # low-pass factor on the derivative (1 = no filter)
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_error = None
        self.d_filt = 0.0

    def update(self, error: float, dt: float) -> float:
        if dt <= 0:
            dt = 1e-3
        if self.prev_error is None:
            self.prev_error = error
        d = (error - self.prev_error) / dt
        self.d_filt = self.d_alpha * d + (1 - self.d_alpha) * self.d_filt
        self.prev_error = error

        candidate = self.integral + error * dt
        if self.ki != 0:
            candidate = max(-self.i_limit / abs(self.ki), min(self.i_limit / abs(self.ki), candidate))
        out_unsat = self.kp * error + self.ki * candidate + self.kd * self.d_filt
        out = max(self.out_min, min(self.out_max, out_unsat))
        if out == out_unsat or (out_unsat > self.out_max and error < 0) or (out_unsat < self.out_min and error > 0):
            self.integral = candidate                 # conditional integration (anti-windup)
        return out
