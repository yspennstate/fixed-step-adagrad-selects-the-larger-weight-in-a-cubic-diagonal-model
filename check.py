#!/usr/bin/env python3
"""Check the cubic AdaGrad identities along deterministic trajectories."""

import argparse
from math import log, sqrt
try:
    from resource import RUSAGE_SELF, getrusage
except ImportError:
    getrusage = None


def check_trajectory(weight, epsilon, scale, maximum_steps, target, prefix_only):
    weights = (1.0, weight)
    floor = sqrt(epsilon)
    step = 0.95 * floor / (72 * (1 + weight**2))
    constant = (weight / step + 3 * step * weight) / floor
    coordinates = [scale, scale]
    histories = [epsilon, epsilon]
    errors = [0.0, 0.0]
    residual = 1.0 - (1 + weight) * scale**3
    count = 0

    while count < maximum_steps and residual > target:
        for i, coefficient in enumerate(weights):
            coordinate = coordinates[i]
            gradient = 3 * coefficient * residual * coordinate**2
            histories[i] += gradient**2
            denominator = sqrt(histories[i])
            updated = coordinate + step * gradient / denominator
            reciprocal_drop = 3 * step * coefficient * residual / (
                denominator + 3 * step * coefficient * residual * coordinate
            )
            observed_drop = (updated - coordinate) / (coordinate * updated)
            assert abs(observed_drop - reciprocal_drop) < 2e-12
            assert updated >= coordinate > 0.0
            history_bound = coefficient * (updated**3 - scale**3) / step
            assert denominator - floor <= history_bound + 2e-12
            error = 3 * step * residual / floor - reciprocal_drop / coefficient
            assert error >= -2e-15
            errors[i] += error
            coordinates[i] = updated

        first, second = coordinates
        next_residual = 1.0 - (first**3 + weight * second**3)
        assert residual / 2 - 2e-15 <= next_residual <= residual + 2e-15
        residual = next_residual
        count += 1

    assert (prefix_only and count == maximum_steps) or residual <= target
    assert max(errors) <= 2 * constant * log(1 / scale) + 2e-12
    first, second = coordinates
    balance = (1.0 - 1.0 / weight) / scale + 1.0 / (weight * second)
    balance += errors[0] - errors[1]
    assert abs(balance - 1.0 / first) <= 2e-7
    if weight == 1.0:
        assert first == second
        assert abs(first**3 - 0.5) <= target
    print(
        f"r={weight:g} eps={epsilon:g} s={scale:g} eta={step:.8g} "
        f"steps={count} residual={residual:.8g} u1/s={first / scale:.8g} "
        f"cube_pair=({first**3:.8g},{second**3:.8g}) "
        f"mode={'prefix' if prefix_only else 'target'}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--target", type=float, required=True)
    arguments = parser.parse_args()
    cases = [
        (2.0, 4.0, 0.02),
        (2.0, 4.0, 0.005),
        (2.0, 4.0, 0.001),
        (4.0, 16.0, 0.01),
        (4.0, 16.0, 0.002),
        (1.125, 1.0, 0.003),
        (1.0, 4.0, 0.02),
    ]
    print("Seed: none (deterministic).")
    print(f"Sizes: {len(cases)} target runs with step cap {arguments.max_steps}; "
          "1 prefix run with 2000 steps.")
    print(f"Residual target for target runs: {arguments.target:.8g}.")
    for case in cases:
        check_trajectory(*case, arguments.max_steps, arguments.target, False)
    check_trajectory(16.0, 1.0 / 4096, 0.001, 2000, arguments.target, True)
    print("PASS: sampled history, residual, reciprocal, balance and symmetry checks.")
    if getrusage is not None:
        print(f"Peak process RSS: {getrusage(RUSAGE_SELF).ru_maxrss} KiB.")


if __name__ == "__main__":
    main()
