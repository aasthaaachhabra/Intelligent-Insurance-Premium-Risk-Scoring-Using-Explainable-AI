"""
P.R.I.M.A. Mathematical Formulation Module
==========================================
Implementation of the rigorous mathematical formulation for Agricultural & Crop Insurance
Risk Indexing, Composite Dynamic Risk Scoring, NSGA-II Multi-Objective Calibration,
and Dynamic Model Averaging (DMA) Ensemble.

References:
-----------
1. Social Inflation Score: SI(t) = [L(t)/L(t-1)] / [CPI(t)/CPI(t-1)] - 1
2. Climate Risk Score: CR(t) = alpha^T z(t) = alpha_1 * T_anom(t) + alpha_2 * P_var(t) + alpha_3 * E_freq(t)
3. Carbon Credit Risk: CC(t) = beta^T y(t) = beta_1 * Q_score(t) + beta_2 * P_vol(t) + beta_3 * D_risk(t)
4. Parametric Trigger: PT(t) = phi(theta(t)) * 1_{theta(t) >= t0}
5. Liquidity / Loss Ratio & Portfolio Stability: LR(t) = ell(X_LR(t)), PS(t) = s(X_PS(t))
6. Composite Dynamic Risk Score: R(t) = rho^T C(t) = sum_{i=1}^6 rho_i * C_i(t), rho in Delta
7. NSGA-II Calibration: min_{rho in S} (f_1(rho), ..., f_K(rho)), Pareto set P*
8. Dynamic Model Averaging (DMA): EW-MSE tracking, softmax weighting, ensemble prediction
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


# ==============================================================================
# 1. Social Inflation Score (SI) - IMG-20260928-WA0009.jpg
# ==============================================================================
@dataclass
class SocialInflationModel:
    """
    Computes Social Inflation Score:
        SI(t) = [L(t) / L(t-1)] / [CPI(t) / CPI(t-1)] - 1
              = [L(t) * CPI(t-1)] / [L(t-1) * CPI(t)] - 1

    where:
        L(t)   : Aggregate claim severity index (or average claim size) at time t
        CPI(t) : Consumer Price Index at time t
    Measures claims inflation relative to general consumer price inflation.
    """

    @staticmethod
    def calculate_si(
        l_t: Union[float, np.ndarray],
        l_prev: Union[float, np.ndarray],
        cpi_t: Union[float, np.ndarray],
        cpi_prev: Union[float, np.ndarray],
        eps: float = 1e-8,
    ) -> Union[float, np.ndarray]:
        """
        Calculates SI(t). Handles scalar and vector inputs.
        """
        numerator = np.asarray(l_t, dtype=float) * np.asarray(cpi_prev, dtype=float)
        denominator = np.asarray(l_prev, dtype=float) * np.asarray(cpi_t, dtype=float) + eps
        return (numerator / denominator) - 1.0


# ==============================================================================
# 2. Climate Risk Score (CR) - IMG-20260928-WA0010.jpg
# ==============================================================================
@dataclass
class ClimateRiskModel:
    """
    Computes Climate Risk Score:
        z(t)  := (T_anom(t), P_var(t), E_freq(t))^T in R^3
        alpha := (alpha_1, alpha_2, alpha_3)^T
        CR(t) = alpha^T z(t) = alpha_1 * T_anom(t) + alpha_2 * P_var(t) + alpha_3 * E_freq(t)

    where:
        T_anom(t) : Temperature anomaly (deviation from baseline)
        P_var(t)  : Precipitation variability (deviation or coefficient of variation)
        E_freq(t) : Extreme event frequency (e.g. frost + heatwave occurrence count/rate)
    """

    alpha: np.ndarray = field(default_factory=lambda: np.array([0.40, 0.35, 0.25]))

    def __post_init__(self):
        self.alpha = np.asarray(self.alpha, dtype=float)
        if self.alpha.shape != (3,):
            raise ValueError(f"alpha must be of length 3, got shape {self.alpha.shape}")

    def calculate_cr(
        self,
        t_anom: Union[float, np.ndarray],
        p_var: Union[float, np.ndarray],
        e_freq: Union[float, np.ndarray],
        alpha: Optional[np.ndarray] = None,
    ) -> Union[float, np.ndarray]:
        """Calculates CR(t) = alpha_1 * T_anom + alpha_2 * P_var + alpha_3 * E_freq."""
        a = self.alpha if alpha is None else np.asarray(alpha, dtype=float)
        t_a = np.asarray(t_anom, dtype=float)
        p_v = np.asarray(p_var, dtype=float)
        e_f = np.asarray(e_freq, dtype=float)
        return a[0] * t_a + a[1] * p_v + a[2] * e_f


# ==============================================================================
# 3. Carbon Credit Risk (CC) - IMG-20260928-WA0006.jpg
# ==============================================================================
@dataclass
class CarbonCreditRiskModel:
    """
    Computes Carbon Credit Risk:
        y(t) := (Q_score(t), P_vol(t), D_risk(t))^T in R^3
        beta := (beta_1, beta_2, beta_3)^T
        CC(t) = beta^T y(t) = beta_1 * Q_score(t) + beta_2 * P_vol(t) + beta_3 * D_risk(t)

    where:
        Q_score(t) : Carbon credit quality score / offset integrity index
        P_vol(t)   : Carbon price volatility
        D_risk(t)  : Carbon delivery / permanence / reversal risk
    """

    beta: np.ndarray = field(default_factory=lambda: np.array([0.30, 0.40, 0.30]))

    def __post_init__(self):
        self.beta = np.asarray(self.beta, dtype=float)
        if self.beta.shape != (3,):
            raise ValueError(f"beta must be of length 3, got shape {self.beta.shape}")

    def calculate_cc(
        self,
        q_score: Union[float, np.ndarray],
        p_vol: Union[float, np.ndarray],
        d_risk: Union[float, np.ndarray],
        beta: Optional[np.ndarray] = None,
    ) -> Union[float, np.ndarray]:
        """Calculates CC(t) = beta_1 * Q_score + beta_2 * P_vol + beta_3 * D_risk."""
        b = self.beta if beta is None else np.asarray(beta, dtype=float)
        q = np.asarray(q_score, dtype=float)
        pv = np.asarray(p_vol, dtype=float)
        dr = np.asarray(d_risk, dtype=float)
        return b[0] * q + b[1] * pv + b[2] * dr


# ==============================================================================
# 4. Parametric Trigger (PT) - IMG-20260928-WA0007.jpg
# ==============================================================================
@dataclass
class ParametricTriggerModel:
    """
    Computes Parametric Trigger payout / risk:
        PT(t) = phi(theta(t)) * 1_{theta(t) >= t0}

    where:
        theta(t) : Trigger metric (e.g. cumulative chill deficit, drought index, frost hours)
        t0       : Parametric threshold
        1_{...}  : Indicator function: 1 if theta(t) >= t0, else 0
        phi(.)   : Deterministic payout mapping:
                   Linear: phi(theta) = a * (theta - t0)
                   Tiered / Capped: phi(theta) = min(max_payout, a * (theta - t0))
    """

    threshold: float = 10.0
    slope: float = 1.0
    payout_mode: str = "linear"  # "linear" or "tiered"
    cap: Optional[float] = None

    def calculate_pt(
        self,
        theta: Union[float, np.ndarray],
        t0: Optional[float] = None,
        slope: Optional[float] = None,
        cap: Optional[float] = None,
    ) -> Union[float, np.ndarray]:
        """Calculates PT(t) = phi(theta(t)) * 1_{theta(t) >= t0}."""
        th = np.asarray(theta, dtype=float)
        thresh = self.threshold if t0 is None else float(t0)
        s = self.slope if slope is None else float(slope)
        c = self.cap if cap is None else cap

        # Indicator function 1_{theta >= t0}
        indicator = (th >= thresh).astype(float)

        # Deterministic payout function phi(theta)
        if self.payout_mode == "tiered":
            # Example tiered function: step thresholds
            excess = np.maximum(0.0, th - thresh)
            payout = np.where(excess > 10.0, 3.0 * s, np.where(excess > 5.0, 2.0 * s, s))
        else:
            # Linear payout: a * (theta - t0)
            payout = s * np.maximum(0.0, th - thresh)

        if c is not None:
            payout = np.minimum(payout, float(c))

        return payout * indicator


# ==============================================================================
# 5. Liquidity / Loss Ratio (LR) & Portfolio Stability / Sentiment (PS) - IMG-20260928-WA0007.jpg
# ==============================================================================
@dataclass
class LiquidityLossRatioModel:
    """
    Computes Liquidity / Loss Ratio scalar:
        LR(t) = ell(X_LR(t))
    where ell is a measurable scalar function of input features X_LR(t)
    (e.g. rolling liquidity coverage ratio, moving-average loss ratio, normalized loss cost).
    """

    mode: str = "linear"  # "linear", "exponential", or "sigmoid"
    scale: float = 1.0

    def calculate_lr(
        self,
        x_lr: Union[float, np.ndarray],
        scale: Optional[float] = None,
    ) -> Union[float, np.ndarray]:
        x = np.asarray(x_lr, dtype=float)
        s = self.scale if scale is None else float(scale)
        if self.mode == "sigmoid":
            return 1.0 / (1.0 + np.exp(-s * (x - 0.5)))
        elif self.mode == "exponential":
            return np.exp(np.clip(s * x, -10.0, 10.0))
        # Default linear mapping
        return s * x


@dataclass
class PortfolioStabilitySentimentModel:
    """
    Computes Portfolio Stability / Policy Sentiment scalar:
        PS(t) = s(X_PS(t))
    where s is a measurable scalar function of input features X_PS(t)
    (e.g. sentiment index, policy retention rate, stability metrics).
    """

    mode: str = "linear"  # "linear" or "normalized"
    scale: float = 1.0

    def calculate_ps(
        self,
        x_ps: Union[float, np.ndarray],
        scale: Optional[float] = None,
    ) -> Union[float, np.ndarray]:
        x = np.asarray(x_ps, dtype=float)
        s = self.scale if scale is None else float(scale)
        if self.mode == "normalized":
            # Normalized to [0, 1] bounded range
            return np.clip(s * x, 0.0, 1.0)
        return s * x


# ==============================================================================
# 6. Composite Dynamic Risk Score - IMG-20260928-WA0011.jpg
# ==============================================================================
@dataclass
class CompositeDynamicRiskScore:
    """
    Stack component vector:
        C(t) := (SI(t), CR(t), CC(t), PT(t), LR(t), PS(t))^T in R^6

    Composite dynamic risk score:
        R(t) = rho^T C(t) = sum_{i=1}^6 rho_i * C_i(t)

    where rho in Delta is a convex combination (or non-negative scaling):
        sum_{i=1}^6 rho_i = 1, rho_i >= 0
    """

    rho: np.ndarray = field(
        default_factory=lambda: np.array([0.15, 0.25, 0.15, 0.20, 0.15, 0.10])
    )

    def __post_init__(self):
        self.rho = np.asarray(self.rho, dtype=float)
        if self.rho.shape != (6,):
            raise ValueError(f"rho must have 6 elements, got {self.rho.shape}")

    @staticmethod
    def stack_components(
        si: Union[float, np.ndarray],
        cr: Union[float, np.ndarray],
        cc: Union[float, np.ndarray],
        pt: Union[float, np.ndarray],
        lr: Union[float, np.ndarray],
        ps: Union[float, np.ndarray],
    ) -> np.ndarray:
        """
        Stacks components into C(t) in R^6 (or matrix N x 6 if arrays are passed).
        """
        arrays = [np.asarray(comp, dtype=float) for comp in [si, cr, cc, pt, lr, ps]]
        if arrays[0].ndim == 0:
            return np.array([float(a) for a in arrays])
        return np.column_stack(arrays)

    def calculate_r(
        self,
        c_matrix: np.ndarray,
        rho: Optional[np.ndarray] = None,
    ) -> Union[float, np.ndarray]:
        """
        Calculates R(t) = rho^T C(t).
        If c_matrix is 1D (6,), returns scalar.
        If c_matrix is 2D (N, 6), returns 1D array of shape (N,).
        """
        weights = self.rho if rho is None else np.asarray(rho, dtype=float)
        c = np.asarray(c_matrix, dtype=float)
        if c.ndim == 1:
            if c.shape[0] != 6:
                raise ValueError(f"C(t) must have 6 components, got {c.shape[0]}")
            return float(np.dot(weights, c))
        elif c.ndim == 2:
            if c.shape[1] != 6:
                raise ValueError(f"C(t) matrix must have 6 columns, got {c.shape[1]}")
            return np.dot(c, weights)
        else:
            raise ValueError("c_matrix must be 1D or 2D")


# ==============================================================================
# 7. Calibration of rho via Multi-Objective Optimization (NSGA-II) - IMG-20260928-WA0008.jpg
# ==============================================================================
class NSGA2Calibrator:
    """
    Formalizes weight selection as a multi-objective optimization problem:
        min_{rho in S} F(rho) = (f_1(rho), ..., f_K(rho))
    where S = Delta (simplex: rho >= 0, sum rho_i = 1) or S = {rho >= 0}.

    Objectives:
        f_1(rho) = ES_alpha(L^rho) : Expected Shortfall at tail level alpha (e.g. 0.95)
                                     of portfolio losses L^rho induced by score R
        f_2(rho) = E[R(t)]         : Expected risk score (or capital cost)
        f_3(rho) = Var(R(t))       : Score volatility
        f_4(rho) = Cost(rho)       : Hedging / capital allocation cost

    Implements NSGA-II:
        - Non-dominated sorting
        - Crowding distance assignment
        - Pareto frontier set P* approximation
        - Simplex projection / normalization for valid weights rho in Delta
    """

    def __init__(
        self,
        c_matrix: np.ndarray,
        losses_base: Optional[np.ndarray] = None,
        alpha_es: float = 0.95,
        pop_size: int = 50,
        n_gen: int = 40,
        mutation_rate: float = 0.15,
        crossover_rate: float = 0.85,
        random_state: int = 42,
    ):
        self.c_matrix = np.asarray(c_matrix, dtype=float)
        if self.c_matrix.ndim != 2 or self.c_matrix.shape[1] != 6:
            raise ValueError(f"c_matrix must have shape (N, 6), got {self.c_matrix.shape}")
        self.n_samples = self.c_matrix.shape[0]
        self.losses_base = (
            np.ones(self.n_samples) if losses_base is None else np.asarray(losses_base, dtype=float)
        )
        self.alpha_es = alpha_es
        self.pop_size = pop_size
        self.n_gen = n_gen
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.rng = np.random.RandomState(random_state)

    @staticmethod
    def project_to_simplex(v: np.ndarray) -> np.ndarray:
        """Projects a vector v onto the probability simplex {x >= 0, sum x = 1}."""
        v_clipped = np.maximum(v, 0.0)
        s = v_clipped.sum()
        if s <= 1e-12:
            return np.ones(len(v)) / len(v)
        return v_clipped / s

    def evaluate_objectives(self, rho: np.ndarray) -> np.ndarray:
        """
        Evaluates objective vector F(rho) = (f1, f2, f3, f4):
            f1: Expected Shortfall (CVaR) of L^rho = R(t) * losses_base at alpha
            f2: Expected risk score E[R(t)]
            f3: Score variance Var(R(t))
            f4: Capital / hedging cost Cost(rho) = sum_i c_i * rho_i + 0.1 * ||rho||^2
        """
        r_t = np.dot(self.c_matrix, rho)
        l_rho = r_t * self.losses_base

        # f1: Expected Shortfall at tail alpha
        var_thresh = np.quantile(l_rho, self.alpha_es)
        tail_losses = l_rho[l_rho >= var_thresh]
        f1_es = float(np.mean(tail_losses)) if len(tail_losses) > 0 else float(var_thresh)

        # f2: Expected risk score
        f2_mean = float(np.mean(r_t))

        # f3: Score volatility
        f3_var = float(np.var(r_t))

        # f4: Hedging / capital cost
        cost_weights = np.array([1.2, 1.5, 1.1, 1.4, 1.0, 0.9])
        f4_cost = float(np.dot(cost_weights, rho) + 0.1 * np.sum(rho**2))

        return np.array([f1_es, f2_mean, f3_var, f4_cost])

    @staticmethod
    def dominates(f_a: np.ndarray, f_b: np.ndarray) -> bool:
        """Returns True if f_a dominates f_b in minimization (all <= and at least one <)."""
        return np.all(f_a <= f_b) and np.any(f_a < f_b)

    def fast_non_dominated_sort(self, population_objs: np.ndarray) -> List[List[int]]:
        """Fast non-dominated sorting returning list of Pareto fronts [F1, F2, ...]."""
        n = len(population_objs)
        domination_counts = np.zeros(n, dtype=int)
        dominated_indices = [[] for _ in range(n)]
        fronts: List[List[int]] = [[]]

        for p in range(n):
            for q in range(p + 1, n):
                if self.dominates(population_objs[p], population_objs[q]):
                    dominated_indices[p].append(q)
                    domination_counts[q] += 1
                elif self.dominates(population_objs[q], population_objs[p]):
                    dominated_indices[q].append(p)
                    domination_counts[p] += 1

            if domination_counts[p] == 0:
                fronts[0].append(p)

        curr_front = 0
        while curr_front < len(fronts) and len(fronts[curr_front]) > 0:
            next_front = []
            for p in fronts[curr_front]:
                for q in dominated_indices[p]:
                    domination_counts[q] -= 1
                    if domination_counts[q] == 0:
                        next_front.append(q)
            curr_front += 1
            if len(next_front) > 0:
                fronts.append(next_front)

        return fronts

    @staticmethod
    def calculate_crowding_distance(front: List[int], objs: np.ndarray) -> np.ndarray:
        """Calculates crowding distances for a single Pareto front."""
        m_objs = objs.shape[1]
        distances = np.zeros(len(front))
        if len(front) <= 2:
            return np.full(len(front), np.inf)

        front_objs = objs[front]
        for m in range(m_objs):
            sorted_order = np.argsort(front_objs[:, m])
            distances[sorted_order[0]] = np.inf
            distances[sorted_order[-1]] = np.inf
            obj_min = front_objs[sorted_order[0], m]
            obj_max = front_objs[sorted_order[-1], m]
            norm = (obj_max - obj_min) if (obj_max - obj_min) > 1e-12 else 1.0

            for i in range(1, len(front) - 1):
                distances[sorted_order[i]] += (
                    front_objs[sorted_order[i + 1], m] - front_objs[sorted_order[i - 1], m]
                ) / norm

        return distances

    def run(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Executes NSGA-II optimization.
        Returns:
            pareto_weights: (P, 6) Pareto set P*
            pareto_objs:    (P, 4) Objective values on the Pareto front
            best_weight:    (6,) Compromise weight vector selected via ASF
        """
        # Initial population on simplex
        pop = self.rng.dirichlet(np.ones(6), size=self.pop_size)
        objs = np.array([self.evaluate_objectives(ind) for ind in pop])

        for gen in range(self.n_gen):
            # Tournament selection and breeding
            offspring = []
            for _ in range(self.pop_size):
                if self.rng.rand() < self.crossover_rate:
                    p1, p2 = pop[self.rng.choice(self.pop_size, 2, replace=False)]
                    lam = self.rng.beta(2.0, 2.0)
                    child = lam * p1 + (1.0 - lam) * p2
                else:
                    child = pop[self.rng.choice(self.pop_size)].copy()

                # Mutation
                if self.rng.rand() < self.mutation_rate:
                    noise = self.rng.normal(0, 0.05, size=6)
                    child = child + noise

                child = self.project_to_simplex(child)
                offspring.append(child)

            offspring = np.array(offspring)
            offspring_objs = np.array([self.evaluate_objectives(ind) for ind in offspring])

            # Combine parent and offspring
            combined_pop = np.vstack([pop, offspring])
            combined_objs = np.vstack([objs, offspring_objs])

            # Fast non-dominated sort
            fronts = self.fast_non_dominated_sort(combined_objs)

            # Select next generation
            new_pop, new_objs = [], []
            for front in fronts:
                if len(new_pop) + len(front) <= self.pop_size:
                    new_pop.extend(combined_pop[front])
                    new_objs.extend(combined_objs[front])
                else:
                    # Fill remainder using crowding distance
                    needed = self.pop_size - len(new_pop)
                    cd = self.calculate_crowding_distance(front, combined_objs)
                    top_indices = np.argsort(cd)[::-1][:needed]
                    for idx in top_indices:
                        new_pop.append(combined_pop[front[idx]])
                        new_objs.append(combined_objs[front[idx]])
                if len(new_pop) >= self.pop_size:
                    break

            pop = np.array(new_pop[: self.pop_size])
            objs = np.array(new_objs[: self.pop_size])

        # Final Pareto front (Front 0)
        final_fronts = self.fast_non_dominated_sort(objs)
        pareto_indices = final_fronts[0]
        pareto_weights = pop[pareto_indices]
        pareto_objs = objs[pareto_indices]

        # Select best compromise using Achievement Scalarization Function (ASF)
        ideal_pt = np.min(pareto_objs, axis=0)
        nadir_pt = np.max(pareto_objs, axis=0)
        denom = np.where(nadir_pt - ideal_pt > 1e-12, nadir_pt - ideal_pt, 1.0)
        norm_objs = (pareto_objs - ideal_pt) / denom
        asf_scores = np.max(norm_objs, axis=1)
        best_idx = int(np.argmin(asf_scores))
        best_weight = pareto_weights[best_idx]

        return pareto_weights, pareto_objs, best_weight


# ==============================================================================
# 8. Dynamic Model Averaging (DMA Ensemble) - IMG-20260928-WA0012.jpg
# ==============================================================================
class DynamicModelAveraging:
    """
    Dynamic Model Averaging (DMA) ensemble for M predictive models:
        Instantaneous squared error:
            SE_m(t) = (p^{(m)}(t) - p^obs(t))^2

        Exponentially-weighted mean squared error (EW-MSE):
            MSE_m(t) = gamma * MSE_m(t-1) + (1 - gamma) * SE_m(t),  gamma in [0, 1)

        Normalized softmax weights (inverse-error, with min MSE subtraction):
            w_m(t) = exp(-lambda * (MSE_m(t) - min_j MSE_j(t))) /
                     sum_{j=1}^M exp(-lambda * (MSE_j(t) - min_k MSE_k(t)))

        DMA ensemble prediction:
            p_hat(t) = sum_{m=1}^M w_m(t) * p^{(m)}(t)

    where:
        lambda > 0 controls sensitivity to performance differences.
        gamma in [0, 1) controls memory (smaller gamma -> faster adaptation).
    """

    def __init__(
        self,
        n_models: int = 3,
        gamma: float = 0.90,
        lambd: float = 10.0,
        initial_mse: Optional[Union[float, List[float], np.ndarray]] = 0.05,
        model_names: Optional[List[str]] = None,
    ):
        self.n_models = n_models
        self.gamma = float(gamma)
        self.lambd = float(lambd)
        if not (0.0 <= self.gamma < 1.0):
            raise ValueError(f"gamma must be in [0, 1), got {self.gamma}")
        if self.lambd <= 0.0:
            raise ValueError(f"lambda must be > 0, got {self.lambd}")

        if initial_mse is None:
            self.mse = np.zeros(n_models, dtype=float)
        elif isinstance(initial_mse, (int, float)):
            self.mse = np.full(n_models, float(initial_mse), dtype=float)
        else:
            self.mse = np.asarray(initial_mse, dtype=float)

        self.model_names = (
            [f"Model_{i+1}" for i in range(n_models)] if model_names is None else model_names
        )
        self.weights = self.compute_weights(self.mse)
        self.history: List[dict] = []

    def compute_weights(self, mse_vector: np.ndarray) -> np.ndarray:
        """
        Computes numerically stable softmax weights:
            w_m(t) = exp(-lambda * (MSE_m(t) - min MSE)) / sum exp(-lambda * (MSE_j(t) - min MSE))
        """
        mse = np.asarray(mse_vector, dtype=float)
        min_mse = np.min(mse)
        scaled_diff = -self.lambd * (mse - min_mse)
        # Numerical guard against underflow/overflow
        exp_vals = np.exp(np.clip(scaled_diff, -50.0, 50.0))
        sum_exp = np.sum(exp_vals)
        if sum_exp <= 1e-12:
            return np.ones(self.n_models) / self.n_models
        return exp_vals / sum_exp

    def predict(self, predictions: Union[List[float], np.ndarray]) -> float:
        """Computes DMA ensemble prediction p_hat(t) = sum_{m=1}^M w_m(t) * p^{(m)}(t)."""
        preds = np.asarray(predictions, dtype=float)
        if preds.shape != (self.n_models,):
            raise ValueError(f"Expected {self.n_models} predictions, got {preds.shape}")
        return float(np.dot(self.weights, preds))

    def update(
        self,
        predictions: Union[List[float], np.ndarray],
        observed: float,
        step: Optional[int] = None,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Updates DMA performance:
        1. Calculates prediction p_hat(t) using current weights
        2. Calculates instantaneous squared errors: SE_m(t) = (p^{(m)}(t) - p^obs(t))^2
        3. Updates EW-MSE: MSE_m(t) = gamma * MSE_m(t-1) + (1 - gamma) * SE_m(t)
        4. Updates softmax weights w_m(t)
        """
        preds = np.asarray(predictions, dtype=float)
        obs = float(observed)

        # 1. Prediction with prior weights
        p_hat = float(np.dot(self.weights, preds))

        # 2. Instantaneous squared error
        se = (preds - obs) ** 2

        # 3. EW-MSE update
        self.mse = self.gamma * self.mse + (1.0 - self.gamma) * se

        # 4. Softmax weights update
        self.weights = self.compute_weights(self.mse)

        # Log history
        record = {
            "step": len(self.history) if step is None else step,
            "predictions": preds.tolist(),
            "observed": obs,
            "p_hat": p_hat,
            "se": se.tolist(),
            "mse": self.mse.tolist(),
            "weights": self.weights.tolist(),
        }
        self.history.append(record)

        return p_hat, self.weights, self.mse
