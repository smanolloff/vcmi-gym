import math


def calc_power_ratio(a: int, b: int) -> float:
    """
    Calculate the relative combat strength of two armies `a` and `b`.

    Unlike a simple army value ratio, the power ratio measures the
    expected combat outcome in terms of casualties sustained by the
    winning army.

    The calculation assumes that both armies consist of the same
    representative unit type and fight continuously and simultaneously.
    Each army's damage output is proportional to its remaining strength.

    Under this model (Lanchester's square law), the surviving strength
    of the winning army is:

        survivors = sqrt(winner**2 - loser**2)

    The power ratio is defined as the winning army's initial strength
    divided by its casualties, inverted when army B wins.

    The model is scale-independent and symmetric:

        calc_power_ratio(a, b) == 1 / calc_power_ratio(b, a)

    It ignores discrete attacks, first-attacker advantage, retaliation,
    individual creature statistics and special abilities.

    Args:
        a: Positive initial strength of army A.
        b: Positive initial strength of army B.

    Returns:
        > 1.0: A wins. A's initial strength divided by its casualties.
        < 1.0: B wins. B's casualties divided by its initial strength.
        = 1.0: Equal armies, resulting in mutual destruction.

    Examples:
        | A    | B    | Survivors | Value ratio | Power ratio |
        |-----:|-----:|----------:|------------:|------------:|
        | 1000 | 500  | (A) 866   | 2.0         | 7.46        |
        | 500  | 1000 | (B) 866   | 0.5         | 0.13        |
        | 1000 | 800  | (A) 600   | 1.25        | 2.5         |
        | 1000 | 1000 | None.     | 1.0         | 1.0         |
        | 1000 | 100  | (A) 995   | 10.0        | 199.5       |
    """
    assert a > 0 and b > 0, f"{a} > 0 and {b} > 0"
    r = min(a, b) / max(a, b)
    losses = r**2 / (1 + math.sqrt(1 - r**2))
    return 1 / losses if a >= b else losses

def calc_reward_powermod(
    a: int, b: int
) -> float:
    """Return the scaled, capped inverse power ratio of the two armies."""
    scale = 1.0
    cap = 50.0

    assert scale > 0, scale
    assert cap > 1, cap

    ratio = calc_power_ratio(a, b)
    scaled = math.pow(ratio, -scale)
    capped = min(cap, max(1 / cap, scaled))

    return capped

def call2(ratio: float):
    a = round(1000 * ratio / (1 + ratio))
    b = 1000 - a

    r = calc_power_ratio(a, b)
    print(f"NEW mod: ratio={ratio} a={a} b={b} => r={r:.4f}")
    return r


call2(1.155)
# call2(2)
