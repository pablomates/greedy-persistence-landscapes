"""Regression checks for corrected PI coordinates, matching and exact-class rates."""
import numpy as np
from gudhi.representations import PersistenceImage
from tdagreedy import greedy
from experiments import Blocks, persistence_images, matched_fraction


def main():
    # A positive birth exposes accidental double birth-persistence conversion.
    bars = np.array([[0.4, 0.9], [0.1, 0.3]])
    got = persistence_images([[bars]], Blocks([1.0], 51, 10), res=12)
    expected = PersistenceImage(bandwidth=1/30, resolution=[12, 12],
        im_range=[0, 1, 0, 1], weight=lambda x: x[1]).fit_transform([bars])
    wrong = PersistenceImage(bandwidth=1/30, resolution=[12, 12],
        im_range=[0, 1, 0, 1], weight=lambda x: x[1]).fit_transform(
            [np.column_stack([bars[:, 0], bars[:, 1]-bars[:, 0]])])
    np.testing.assert_allclose(got, expected)
    assert not np.allclose(got, wrong)
    empty = persistence_images([[np.empty((0, 2))]], Blocks([1.0], 51, 10), res=12)
    assert np.all(empty == 0)

    # One atom can cover two nearby bars, but cannot match both individually.
    nearby = np.array([[0.1, 0.8], [0.12, 0.82]])
    assert matched_fraction(nearby, np.array([[0.11, 0.81]]), 0.03) == 0.5
    assert matched_fraction(nearby, nearby, 0.03) == 1.0
    assert matched_fraction(nearby, np.empty((0, 2)), 0.03) == 0.0
    assert matched_fraction(nearby, nearby[::-1], 0.0) == 1.0

    # Tied first-step maximisers split under arbitrarily small perturbations.
    tied = np.eye(3)
    target = np.array([1.0, 1.0, 0.0])
    perturb = 1e-7
    inputs = np.column_stack([target + perturb*tied[:, 0], target + perturb*tied[:, 1]])
    for method in ("PGA", "OGA", "GAFR", "COGA", "CGAFR"):
        result = greedy(inputs, tied, method, 1, record=[1])
        np.testing.assert_array_equal(result.supports[0], [0, 1])
        G = tied @ result.codes[1].toarray().T
        np.testing.assert_allclose(np.linalg.norm(G[:, 0]-G[:, 1]), (1+perturb)*np.sqrt(2))

    # These exact targets lie in the positive atomic class. Check the stronger
    # bound and the orthogonality property used in its proof, including codes.
    rng = np.random.default_rng(41)
    for positive in (False, True):
        D = rng.normal(size=(35, 65))
        if positive:
            D = np.abs(D)
        D /= np.linalg.norm(D, axis=0)
        coeff = np.zeros((65, 9))
        for j in range(9):
            coeff[rng.choice(65, 8, replace=False), j] = rng.uniform(.05, 1, 8)
        F = D @ coeff
        M = coeff.sum(axis=0)
        for method in ("OGA", "WCGA", "GAFR", "COGA", "CGAFR"):
            tau = .7 if method == "WCGA" else 1.0
            result = greedy(F, D, method, 16, tau=tau, record=range(1, 17))
            bound = M / np.sqrt(1 + np.arange(1, 17)[:, None] * tau**2)
            assert np.all(result.errors[1:] <= bound + 2e-10), method
            for step, C in result.codes.items():
                G = D @ C.toarray().T
                residual = F-G
                np.testing.assert_allclose(np.linalg.norm(residual, axis=0), result.errors[step], atol=2e-10)
                assert np.max(np.abs(np.sum(residual*G, axis=0))) < 2e-9, method
                if method in ("COGA", "CGAFR"):
                    assert np.all(C.data >= -1e-12)
            # Approximate targets and the zero-mass comparison.
            noisy = F + rng.normal(0, .04, F.shape)
            delta = np.linalg.norm(noisy - F, axis=0)
            tested = greedy(noisy, D, method, 16, tau=tau)
            assert np.all(tested.errors[1:] <= bound + delta + 2e-10), method
            assert np.all(tested.errors[1:] <= np.linalg.norm(noisy, axis=0) + 2e-10), method
    print('PASS: PI coordinates, empty diagrams, one-to-one matching, tie instability, exact and approximate targets, zero-mass comparison and orthogonality')


if __name__ == '__main__':
    main()
