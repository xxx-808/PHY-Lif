"""Joint trajectory scores in Newtons with one registered Monte Carlo rule."""

from __future__ import annotations

import hashlib

import numpy as np

from physbelief.models import NormalDistribution

METRICS = ("energy_score", "mean_frame_crps", "mean_frame_median_mae",
           "variogram_score", "joint_nll")


class TrajectoryEvaluator:
    """ES beta=1; normalized VS p=1, all i<j, weight 1/(j-i).

    ES = mean_m ||X_m-y||_2 - 0.5 mean_m ||X_m-X'_m||_2.
    Two independent fixed banks of iid N(0,I_9), PCG64 and configured draw count.
    Formal E2 uses separate physical-cutoff streams, matched across models and
    epochs. The legacy shared-bank option preserves the integration protocol.
    Neither option uses antithetic pairing.
    VS uses analytic E|X_i-X_j|, so it adds no Monte Carlo noise.
    """

    def __init__(self, *, draws=256, seed=20261123, batch_size=256, device="cpu",
                 sampling="shared_bank"):
        if draws < 2 or batch_size < 1:
            raise ValueError("invalid Monte Carlo settings")
        self.draws, self.seed, self.batch_size = draws, seed, batch_size
        self.device = device
        if sampling not in {"shared_bank", "physical_cutoff_independent"}:
            raise ValueError("unknown sampling protocol")
        self.sampling = sampling
        generator = np.random.Generator(np.random.PCG64(seed))
        self.z = generator.standard_normal((2, draws, 9))

    def _key_bank(self, keys):
        """Independent [2, len(keys), draws, 9] banks, one PCG64 stream per physical cutoff.

        Each key's stream depends only on (seed, key), so generating per batch gives
        exactly the same numbers as generating the whole split at once, while host
        and GPU memory stay bounded by the evaluation batch.
        """
        values = np.empty((2, len(keys), self.draws, 9), dtype=np.float64)
        for i, key in enumerate(keys):
            entropy = int.from_bytes(hashlib.sha256(f"{self.seed}:{key}".encode()).digest()[:16], "little")
            values[:, i] = np.random.Generator(np.random.PCG64(entropy)).standard_normal((2, self.draws, 9))
        return values

    def _checked_keys(self, sample_keys, rows):
        if sample_keys is None:
            raise ValueError("independent sampling requires stable physical cutoff keys")
        keys = list(sample_keys)
        if len(keys) != rows:
            raise ValueError("physical sample keys must align with predictions")
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate physical sample keys")
        return keys

    def energy_score(self, mean, lower, targets, sample_keys=None):
        """Same iid paired-bank estimator; optional binary64 CUDA acceleration."""
        output = []
        independent = self.sampling == "physical_cutoff_independent"
        keys = self._checked_keys(sample_keys, len(mean)) if independent else None
        if str(self.device).startswith("cuda"):
            import torch
            with torch.inference_mode():
                z = torch.as_tensor(self.z, dtype=torch.float64, device=self.device)
                for start in range(0, len(mean), self.batch_size):
                    mu, chol, y = [torch.as_tensor(x[start:start + self.batch_size],
                        dtype=torch.float64, device=self.device) for x in (mean, lower, targets)]
                    if not independent:
                        a = torch.einsum("bij,mj->bmi", chol, z[0])
                        b = torch.einsum("bij,mj->bmi", chol, z[0] - z[1])
                    else:
                        selected = torch.as_tensor(self._key_bank(keys[start:start + len(mu)]),
                                                   dtype=torch.float64, device=self.device)
                        a = torch.einsum("bij,bmj->bmi", chol, selected[0])
                        b = torch.einsum("bij,bmj->bmi", chol, selected[0] - selected[1])
                    values = torch.linalg.vector_norm(a + mu[:, None] - y[:, None], dim=-1).mean(1)
                    values -= 0.5 * torch.linalg.vector_norm(b, dim=-1).mean(1)
                    output.extend(values.cpu().numpy())
        else:
            for start in range(0, len(mean), self.batch_size):
                mu, chol, y = [x[start:start + self.batch_size] for x in (mean, lower, targets)]
                if not independent:
                    a = np.einsum("bij,mj->bmi", chol, self.z[0], optimize=False)
                    b = np.einsum("bij,mj->bmi", chol, self.z[0] - self.z[1], optimize=False)
                else:
                    selected = self._key_bank(keys[start:start + len(mu)])
                    a = np.einsum("bij,bmj->bmi", chol, selected[0], optimize=False)
                    b = np.einsum("bij,bmj->bmi", chol, selected[0] - selected[1], optimize=False)
                es = np.linalg.norm(a + mu[:, None] - y[:, None], axis=-1).mean(1)
                es -= 0.5 * np.linalg.norm(b, axis=-1).mean(1)
                output.extend(es)
        return np.asarray(output)

    @staticmethod
    def validate(mean, lower, targets):
        mean, lower, targets = [np.asarray(x, dtype=np.float64) for x in (mean, lower, targets)]
        if mean.shape != targets.shape or mean.ndim != 2 or mean.shape[1] != 9:
            raise ValueError("mean and targets must have shape [N,9]")
        if not len(mean) or lower.shape != (len(mean), 9, 9):
            raise ValueError("lower must be [N,9,9] for nonempty predictions")
        if not all(np.isfinite(x).all() for x in (mean, lower, targets)):
            raise ValueError("nonfinite distribution or target")
        if np.any(np.triu(lower, 1) != 0) or np.any(np.diagonal(lower, axis1=1, axis2=2) <= 0):
            raise ValueError("invalid Cholesky factor")
        covariance = lower @ np.swapaxes(lower, -1, -2)
        np.linalg.cholesky(covariance)  # Fail explicitly if numerically non-PD.
        return mean, lower, targets

    def score(self, mean, lower, targets, sample_keys=None):
        mean, lower, targets = self.validate(mean, lower, targets)
        output = {name: [] for name in METRICS}
        all_energy = self.energy_score(mean, lower, targets, sample_keys)
        i, j = np.triu_indices(9, 1)
        weights = 1.0 / (j - i)
        for start in range(0, len(mean), self.batch_size):
            mu = mean[start:start + self.batch_size]
            chol = lower[start:start + self.batch_size]
            y = targets[start:start + self.batch_size]
            es = all_energy[start:start + len(mu)]
            cov = chol @ np.swapaxes(chol, -1, -2)
            scale = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
            marginal = NormalDistribution(mu.reshape(-1), scale.reshape(-1))
            output["energy_score"].extend(es)
            output["mean_frame_crps"].extend(marginal.crps(y.reshape(-1)).reshape(-1, 9).mean(1))
            output["mean_frame_median_mae"].extend(np.abs(mu - y).mean(1))
            residual = np.linalg.solve(chol, (y - mu)[..., None])[..., 0]
            nll = 0.5 * (9 * np.log(2 * np.pi) + np.square(residual).sum(1))
            nll += np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(1)
            output["joint_nll"].extend(nll)
            difference = mu[:, i] - mu[:, j]
            variance = np.square(chol[:, i] - chol[:, j]).sum(-1)
            sigma = np.sqrt(variance)
            normal = NormalDistribution(difference.reshape(-1), sigma.reshape(-1))
            # E|D| = CRPS(N(mu,sigma),0) + sigma/sqrt(pi).
            absolute = normal.crps(np.zeros(difference.size)).reshape(difference.shape)
            absolute += sigma / np.sqrt(np.pi)
            vs = ((np.abs(y[:, i] - y[:, j]) - absolute)**2 * weights).sum(1) / weights.sum()
            output["variogram_score"].extend(vs)
        result = {key: np.asarray(values) for key, values in output.items()}
        if not all(np.isfinite(x).all() for x in result.values()):
            raise RuntimeError("nonfinite trajectory score")
        return result


def aggregate(frame):
    """Sample -> episode -> seed -> Validation participant -> macro mean."""
    if set(frame["split"]) != {"validation"}:
        raise ValueError("primary E2 aggregation accepts Validation only")
    identities = ["model", "fold_id", "seed", "sample_id"]
    if frame.duplicated(identities).any():
        raise ValueError("duplicate prediction identity")
    # A fold has exactly one Validation participant; never merge two folds for one person.
    if frame.groupby(["model", "fold_id"])["participant"].nunique().max() != 1:
        raise ValueError("multiple Validation participants in one fold")
    if frame.groupby(["model", "participant"])["fold_id"].nunique().max() != 1:
        raise ValueError("one Validation participant assigned to multiple folds")
    keys = ["model", "fold_id", "participant", "seed"]
    episodes = frame.groupby(keys + ["sequence"], sort=True)[list(METRICS)].mean().reset_index()
    runs = episodes.groupby(keys, sort=True)[list(METRICS)].mean().reset_index()
    participants = runs.groupby(keys[:3], sort=True)[list(METRICS)].mean().reset_index()
    summary = participants.groupby("model", sort=True)[list(METRICS)].mean().reset_index()
    return {"episode": episodes, "run": runs, "participant": participants, "summary": summary}
