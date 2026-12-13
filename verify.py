#!/usr/bin/env python3
"""Checks for "Fixed-step AdaGrad selects the larger weight in a cubic diagonal model".

1. Structural checks of the TeX source.
2. AdaGrad trajectories from (s, s) for several weights r, regularizers epsilon and scales s,
   with the step 0.95 * sqrt(epsilon) / (72 (1 + r^2)) below the bound of the theorem. At every step
   of each trajectory the script checks: positivity and
   monotonicity, h_t / 2 < h_{t+1} < h_t, the accumulator bound, the reciprocal identity, the
   error bound e_{t,i} <= K d_{t,i} u_{t+1,i} / a_i; at the last step it checks the summed bound
   E_i <= 2 K log(u_T / s) and the balance identity 1/u_1 = (1 - 1/r)/s + 1/(r u_2) + E_1 - E_2. It prints
   s / u_1 at the end, which the theorem says tends to 1 - 1/r as s tends to 0.
Only the Python standard library is used.
"""

import re
from math import log, sqrt
from pathlib import Path

TEX = "fixed-step-adagrad-selects-the-larger-weight-in-a-cubic-diagonal-model.tex"


def structural_checks():
    text = Path(__file__).with_name(TEX).read_text(encoding="utf-8")
    stack = []
    for action, environment in re.findall(r"\\(begin|end)\{([^{}]+)\}", text):
        if action == "begin":
            stack.append(environment)
        else:
            assert stack and stack.pop() == environment, environment
    assert not stack
    depth = 0
    for token in re.findall(r"(?<!\\)[{}]", text):
        depth += 1 if token == "{" else -1
        assert depth >= 0
    assert depth == 0
    for opening, closing in ((r"\(", r"\)"), (r"\[", r"\]")):
        assert text.count(opening) == text.count(closing)
    labels = re.findall(r"\\label\{([^{}]+)\}", text)
    assert len(labels) == len(set(labels))
    assert set(re.findall(r"\\(?:eqref|ref)\{([^{}]+)\}", text)) <= set(labels)
    keys = set(re.findall(r"\\bibitem\{([^{}]+)\}", text))
    cited = {key.strip() for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^{}]+)\}", text)
             for key in group.split(",")}
    assert cited == keys, (sorted(cited - keys), sorted(keys - cited))
    assert all(ord(character) >= 32 or character in "\t\n" for character in text)
    print("TeX structural checks passed: environments, grouping, math delimiters, labels and citation keys.")


def trajectory(r, eps, s, max_steps=400_000, target=1e-10):
    a = (1.0, r)
    floor = sqrt(eps)
    eta = 0.95 * floor / (72 * (1 + r * r))
    K = (r / eta + 3 * eta * r) / floor
    u = [s, s]
    acc = [eps, eps]
    E = [0.0, 0.0]
    h = 1.0 - (1 + r) * s ** 3
    assert 0 < h < 1
    t = 0
    while t < max_steps and h > target:
        new = [0.0, 0.0]
        D = [0.0, 0.0]
        for i in range(2):
            g = -3 * a[i] * h * u[i] ** 2
            acc[i] += g * g
            D[i] = sqrt(acc[i])
            new[i] = u[i] - eta * g / D[i]
            delta = new[i] - u[i]
            assert delta > 0
            assert abs(delta - 3 * eta * a[i] * h * u[i] ** 2 / D[i]) <= 1e-12 * max(1.0, delta)
            assert D[i] - floor <= a[i] * (new[i] ** 3 - s ** 3) / eta * (1 + 1e-9) + 1e-15
            d = 3 * eta * a[i] * h / (D[i] + 3 * eta * a[i] * h * u[i])
            assert abs(delta - d * u[i] * new[i]) <= 1e-12 * delta + 4e-16 * new[i]
            e = (d / a[i]) * (D[i] - floor + 3 * eta * a[i] * h * u[i]) / floor
            assert e >= 0
            assert e <= K * d * new[i] / a[i] * (1 + 1e-12)
            assert 0 <= delta / u[i] < 1
            E[i] += e
        h_new = 1.0 - (new[0] ** 3 + r * new[1] ** 3)
        assert h / 2 < h_new < h
        u, h = new, h_new
        t += 1
    assert h <= target, (t, h)
    for i in range(2):
        assert E[i] <= 2 * K * log(u[i] / s) * (1 + 1e-9)
    balance = (1 - 1 / r) / s + 1 / (r * u[1]) + E[0] - E[1]
    assert abs(1 / u[0] - balance) <= 1e-7 * (1 / u[0])
    return t, h, s / u[0]


def main():
    structural_checks()
    for r, eps in ((2.0, 4.0), (4.0, 16.0)):
        print(f"r = {r}, epsilon = {eps}: 1 - 1/r = {1 - 1 / r:.6f}")
        ratios = []
        for s in (0.02, 0.01, 0.005):
            steps, h, ratio = trajectory(r, eps, s)
            ratios.append(ratio)
            print(f"  s = {s:<5} steps = {steps:<8} final residual = {h:.2e}  s/u_1 = {ratio:.6f}")
        gaps = [abs(x - (1 - 1 / r)) for x in ratios]
        assert gaps[0] > gaps[1] > gaps[2], gaps
    print("All trajectory checks passed.")


if __name__ == "__main__":
    main()
