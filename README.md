# Fixed-step AdaGrad selects the larger weight in a cubic diagonal model

Yitzchak Shmalo

Bartolomaeus and Rauhut describe the limits of gradient descent on deep diagonal linear networks and propose extending the analysis to adaptive methods such as AdaGrad. We treat the smallest case of this question: a depth-three diagonal model with one observation and two features of weights $1$ and $r>1$, trained by diagonal AdaGrad with a fixed regularizer $\varepsilon>0$ and a fixed step, from the initialization $(s,s)$. We prove that for every step below an explicit bound the iterates converge to an interpolating point, and that as $s\to0$ the second feature carries the whole prediction while the first parameter is asymptotic to $rs/(r-1)$. This is the selection made by gradient flow. The proof compares the reciprocals of the two coordinates, whose decrements differ from those of gradient flow by terms that sum to $O(\log(1/s))$.

## Files

- `fixed-step-adagrad-selects-the-larger-weight-in-a-cubic-diagonal-model.tex`, `fixed-step-adagrad-selects-the-larger-weight-in-a-cubic-diagonal-model.pdf`: the paper.
- `check.py`: runs the AdaGrad update in double precision for several values of $r$, $\varepsilon$ and $s$ and checks the history bound, the residual, the reciprocal identity, the balance identity and the case $r=1$; output in `CHECK.log` (run as `python3 check.py --max-steps 1200000 --target 1e-10`).
- `verify.py`: structural checks of the TeX source, and along six trajectories the bound on each discrepancy at every step, and the summed bound and the balance identity at the last step; output in `VERIFY.log`.

Both scripts need only Python 3 and its standard library.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25142644 (all versions); current version https://doi.org/10.5281/zenodo.25159112
