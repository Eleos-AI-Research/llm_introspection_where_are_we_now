"""Small statistics helpers."""
import math


def two_prop_z_one_sided(x1, n1, x2, n2):
    """One-sided pooled two-proportion z test of p1 > p2 (as used for the '+' marks in Figure 1). Returns (z, p)."""
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)) if 0 < p < 1 else 0.0
    if se == 0:
        return 0.0, 1.0 if x1 / n1 <= x2 / n2 else 0.0
    z = (x1 / n1 - x2 / n2) / se
    return z, 0.5 * math.erfc(z / math.sqrt(2))
