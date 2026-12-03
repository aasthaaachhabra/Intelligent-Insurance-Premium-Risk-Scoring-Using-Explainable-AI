"""
Comprehensive Test and Verification Suite for P.R.I.M.A. Mathematical Formulation
==================================================================================
Verifies mathematical equations from images:
1. IMG-20260928-WA0009.jpg: SI(t) = [L(t)*CPI(t-1)] / [L(t-1)*CPI(t)] - 1
2. IMG-20260928-WA0010.jpg: CR(t) = alpha_1*T_anom + alpha_2*P_var + alpha_3*E_freq
3. IMG-20260928-WA0006.jpg: CC(t) = beta_1*Q_score + beta_2*P_vol + beta_3*D_risk
4. IMG-20260928-WA0007.jpg: PT(t) = phi(theta(t)) * 1_{theta(t) >= t0}
5. IMG-20260928-WA0007.jpg: LR(t) = ell(X_LR(t)), PS(t) = s(X_PS(t))
6. IMG-20260928-WA0011.jpg: R(t) = sum_{i=1}^6 rho_i * C_i(t), rho in Delta
7. IMG-20260928-WA0008.jpg: NSGA-II Calibration of rho minimizing multi-objectives
8. IMG-20260928-WA0012.jpg: Dynamic Model Averaging (DMA) EW-MSE and softmax ensemble
9. Aligned training_data.csv column and formula validation
"""

import os
import unittest
import numpy as np
import pandas as pd

from mathematical_formulation import (
    SocialInflationModel,
    ClimateRiskModel,
    CarbonCreditRiskModel,
    ParametricTriggerModel,
    LiquidityLossRatioModel,
    PortfolioStabilitySentimentModel,
    CompositeDynamicRiskScore,
    NSGA2Calibrator,
    DynamicModelAveraging,
)


class TestMathematicalFormulation(unittest.TestCase):

    def test_01_social_inflation_score(self):
        """
        Verify SI(t) = [L(t)/L(t-1)] / [CPI(t)/CPI(t-1)] - 1
                     = [L(t)*CPI(t-1)] / [L(t-1)*CPI(t)] - 1
        """
        # Case A: Claims inflation equals CPI inflation -> SI = 0
        l_prev, l_t = 10000.0, 10500.0  # +5%
        cpi_prev, cpi_t = 250.0, 262.5  # +5%
        si = SocialInflationModel.calculate_si(l_t, l_prev, cpi_t, cpi_prev)
        self.assertAlmostEqual(si, 0.0, places=6)

        # Case B: Claims inflation (+10%) exceeds CPI inflation (+5%) -> SI > 0
        l_t_high = 11000.0  # +10%
        expected_si = (11000.0 * 250.0) / (10000.0 * 262.5) - 1.0
        si_high = SocialInflationModel.calculate_si(l_t_high, l_prev, cpi_t, cpi_prev)
        self.assertAlmostEqual(si_high, expected_si, places=6)
        self.assertGreater(si_high, 0.0)

        # Case C: Vectorized test
        l_t_arr = np.array([10500.0, 11000.0])
        l_prev_arr = np.array([10000.0, 10000.0])
        cpi_t_arr = np.array([262.5, 262.5])
        cpi_prev_arr = np.array([250.0, 250.0])
        si_arr = SocialInflationModel.calculate_si(l_t_arr, l_prev_arr, cpi_t_arr, cpi_prev_arr)
        self.assertEqual(len(si_arr), 2)
        self.assertAlmostEqual(si_arr[0], 0.0, places=6)
        self.assertAlmostEqual(si_arr[1], expected_si, places=6)

    def test_02_climate_risk_score(self):
        """
        Verify CR(t) = alpha^T z(t) = alpha_1*T_anom + alpha_2*P_var + alpha_3*E_freq
        """
        alpha = np.array([0.40, 0.35, 0.25])
        model = ClimateRiskModel(alpha=alpha)

        t_anom = 2.0
        p_var = 1.5
        e_freq = 4.0
        expected_cr = 0.40 * 2.0 + 0.35 * 1.5 + 0.25 * 4.0  # 0.8 + 0.525 + 1.0 = 2.325
        cr = model.calculate_cr(t_anom, p_var, e_freq)
        self.assertAlmostEqual(cr, expected_cr, places=6)

        # Vectorized check
        cr_vec = model.calculate_cr(np.array([2.0, 1.0]), np.array([1.5, 2.0]), np.array([4.0, 2.0]))
        self.assertAlmostEqual(cr_vec[0], 2.325, places=6)
        self.assertAlmostEqual(cr_vec[1], 0.40 * 1.0 + 0.35 * 2.0 + 0.25 * 2.0, places=6)

    def test_03_carbon_credit_risk(self):
        """
        Verify CC(t) = beta^T y(t) = beta_1*Q_score + beta_2*P_vol + beta_3*D_risk
        """
        beta = np.array([0.30, 0.40, 0.30])
        model = CarbonCreditRiskModel(beta=beta)

        q_score, p_vol, d_risk = 0.5, 0.3, 0.2
        expected_cc = 0.30 * 0.5 + 0.40 * 0.3 + 0.30 * 0.2  # 0.15 + 0.12 + 0.06 = 0.33
        cc = model.calculate_cc(q_score, p_vol, d_risk)
        self.assertAlmostEqual(cc, expected_cc, places=6)

    def test_04_parametric_trigger(self):
        """
        Verify PT(t) = phi(theta(t)) * 1_{theta(t) >= t0}
        """
        t0 = 10.0
        slope = 0.75
        model = ParametricTriggerModel(threshold=t0, slope=slope, payout_mode="linear")

        # Below threshold: theta < t0 -> PT = 0.0
        pt_below = model.calculate_pt(theta=8.5)
        self.assertEqual(pt_below, 0.0)

        # Exactly at threshold: theta == t0 -> PT = 0.0
        pt_at = model.calculate_pt(theta=10.0)
        self.assertEqual(pt_at, 0.0)

        # Above threshold: theta > t0 -> PT = a * (theta - t0)
        pt_above = model.calculate_pt(theta=14.0)
        expected_pt = 0.75 * (14.0 - 10.0)  # 3.0
        self.assertAlmostEqual(pt_above, expected_pt, places=6)

        # Vectorized check
        thetas = np.array([5.0, 10.0, 12.0])
        pts = model.calculate_pt(thetas)
        self.assertEqual(pts[0], 0.0)
        self.assertEqual(pts[1], 0.0)
        self.assertAlmostEqual(pts[2], 0.75 * 2.0, places=6)

    def test_05_liquidity_and_sentiment(self):
        """
        Verify LR(t) = ell(X_LR(t)), PS(t) = s(X_PS(t))
        """
        lr_model = LiquidityLossRatioModel(mode="linear", scale=1.5)
        self.assertAlmostEqual(lr_model.calculate_lr(0.6), 0.9, places=6)

        ps_model = PortfolioStabilitySentimentModel(mode="normalized", scale=1.0)
        self.assertAlmostEqual(ps_model.calculate_ps(0.75), 0.75, places=6)
        # Bounded check
        self.assertAlmostEqual(ps_model.calculate_ps(1.4), 1.0, places=6)

    def test_06_composite_dynamic_risk_score(self):
        """
        Verify C(t) = (SI, CR, CC, PT, LR, PS)^T in R^6
        and R(t) = rho^T C(t) = sum_{i=1}^6 rho_i * C_i(t)
        """
        rho = np.array([0.15, 0.25, 0.15, 0.20, 0.15, 0.10])
        cdrs = CompositeDynamicRiskScore(rho=rho)

        c_vec = np.array([0.05, 1.20, 0.40, 2.00, 0.70, 0.85])
        expected_r = float(np.dot(rho, c_vec))
        r = cdrs.calculate_r(c_vec)
        self.assertAlmostEqual(r, expected_r, places=6)

        # Matrix check
        c_matrix = np.vstack([c_vec, c_vec * 2.0])
        r_matrix = cdrs.calculate_r(c_matrix)
        self.assertEqual(len(r_matrix), 2)
        self.assertAlmostEqual(r_matrix[0], expected_r, places=6)
        self.assertAlmostEqual(r_matrix[1], expected_r * 2.0, places=6)

    def test_07_nsga2_calibrator(self):
        """
        Verify NSGA-II multi-objective calibration produces Pareto set P*
        with weights on the probability simplex Delta (sum rho_i = 1, rho_i >= 0).
        """
        rng = np.random.RandomState(42)
        c_toy = rng.uniform(0.1, 2.0, size=(100, 6))
        losses_toy = rng.uniform(50.0, 250.0, size=100)

        calibrator = NSGA2Calibrator(
            c_matrix=c_toy,
            losses_base=losses_toy,
            alpha_es=0.95,
            pop_size=20,
            n_gen=10,
            random_state=42,
        )
        pareto_weights, pareto_objs, best_weight = calibrator.run()

        # Check weights are valid simplex members
        self.assertGreater(len(pareto_weights), 0)
        for w in pareto_weights:
            self.assertTrue(np.all(w >= -1e-6))
            self.assertAlmostEqual(np.sum(w), 1.0, places=5)

        self.assertTrue(np.all(best_weight >= -1e-6))
        self.assertAlmostEqual(np.sum(best_weight), 1.0, places=5)
        self.assertEqual(pareto_objs.shape[1], 4)  # 4 objectives

    def test_08_dynamic_model_averaging(self):
        """
        Verify Dynamic Model Averaging (DMA):
        - SE_m(t) = (p^{(m)}(t) - p^obs(t))^2
        - MSE_m(t) = gamma*MSE_m(t-1) + (1-gamma)*SE_m(t)
        - w_m(t) = exp(-lambda*(MSE_m - min MSE)) / sum exp(...)
        - p_hat(t) = sum w_m(t)*p^{(m)}(t)
        """
        dma = DynamicModelAveraging(
            n_models=3,
            gamma=0.90,
            lambd=10.0,
            initial_mse=[0.10, 0.10, 0.10],
            model_names=["M1", "M2", "M3"],
        )

        # Equal MSE initially -> equal weights = 1/3
        init_weights = dma.weights
        for w in init_weights:
            self.assertAlmostEqual(w, 1.0 / 3.0, places=5)

        # Update step: M1 is very accurate, M2 is average, M3 is inaccurate
        preds = np.array([0.9, 0.5, 0.1])
        obs = 1.0  # Target observed is 1
        # SE: M1=(0.9-1)^2=0.01, M2=(0.5-1)^2=0.25, M3=(0.1-1)^2=0.81
        p_hat, new_weights, new_mse = dma.update(preds, obs, step=0)

        # Verify EW-MSE: MSE_m(t) = 0.90 * 0.10 + 0.10 * SE
        expected_mse_m1 = 0.90 * 0.10 + 0.10 * 0.01  # 0.091
        expected_mse_m2 = 0.90 * 0.10 + 0.10 * 0.25  # 0.115
        expected_mse_m3 = 0.90 * 0.10 + 0.10 * 0.81  # 0.171
        self.assertAlmostEqual(new_mse[0], expected_mse_m1, places=6)
        self.assertAlmostEqual(new_mse[1], expected_mse_m2, places=6)
        self.assertAlmostEqual(new_mse[2], expected_mse_m3, places=6)

        # Verify Softmax Weights: M1 has lowest error -> highest weight
        self.assertGreater(new_weights[0], new_weights[1])
        self.assertGreater(new_weights[1], new_weights[2])
        self.assertAlmostEqual(np.sum(new_weights), 1.0, places=6)

        # Numerical stability test against underflow
        large_mse = np.array([100.0, 105.0, 150.0])
        stable_w = dma.compute_weights(large_mse)
        self.assertFalse(np.isnan(stable_w).any())
        self.assertAlmostEqual(np.sum(stable_w), 1.0, places=6)

    def test_09_aligned_dataset_verification(self):
        """
        Verify training_data.csv has all 34 required columns and strictly adheres
        to the mathematical equations.
        """
        csv_path = "P.R.I.M.A.-main/training_data.csv"
        if not os.path.exists(csv_path):
            csv_path = "training_data.csv"
        self.assertTrue(os.path.exists(csv_path), f"training_data.csv not found at {csv_path}")

        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 37671, f"Expected 37671 rows, got {len(df)}")

        required_columns = [
            "Time_Step_t",
            "County",
            "Premium_Rate_per_acre",
            "Claim_Severity_Lt",
            "Claim_Severity_Lag_Lt_minus_1",
            "CPI_t",
            "CPI_Lag_t_minus_1",
            "Social_Inflation_SI",
            "Temp_Anomaly_Tanom",
            "Precip_Variability_Pvar",
            "Extreme_Event_Freq_Efreq",
            "Climate_Risk_CR",
            "Carbon_Quality_Score_Qscore",
            "Carbon_Price_Volatility_Pvol",
            "Carbon_Delivery_Risk_Drisk",
            "Carbon_Credit_Risk_CC",
            "Trigger_Metric_Theta",
            "Parametric_Threshold_t0",
            "Parametric_Trigger_Indicator",
            "Parametric_Payout_PT",
            "Loss_Ratio_Raw_XLR",
            "Liquidity_Loss_Ratio_LR",
            "Policy_Sentiment_Raw_XPS",
            "Portfolio_Stability_PS",
            "Composite_Dynamic_Risk_R",
            "Target_Observed_Claim_pobs",
            "Pred_CART",
            "Pred_XGB",
            "Pred_NN",
            "DMA_Weight_CART",
            "DMA_Weight_XGB",
            "DMA_Weight_NN",
            "DMA_Ensemble_Pred_phat",
            "Dynamic_Premium_Calculated",
        ]
        for col in required_columns:
            self.assertIn(col, df.columns, f"Missing required column: {col}")

        # No nulls
        self.assertFalse(df.isnull().any().any(), "Dataset contains unexpected null values")

        # Verify mathematical relationship on row 10
        row = df.iloc[10]
        # SI equation
        expected_si = (row["Claim_Severity_Lt"] * row["CPI_Lag_t_minus_1"]) / (
            row["Claim_Severity_Lag_Lt_minus_1"] * row["CPI_t"]
        ) - 1.0
        self.assertAlmostEqual(row["Social_Inflation_SI"], expected_si, places=5)

        # Climate Risk equation
        expected_cr = (
            0.40 * row["Temp_Anomaly_Tanom"]
            + 0.35 * row["Precip_Variability_Pvar"]
            + 0.25 * row["Extreme_Event_Freq_Efreq"]
        )
        self.assertAlmostEqual(row["Climate_Risk_CR"], expected_cr, places=5)

        # Carbon Risk equation
        expected_cc = (
            0.30 * row["Carbon_Quality_Score_Qscore"]
            + 0.40 * row["Carbon_Price_Volatility_Pvol"]
            + 0.30 * row["Carbon_Delivery_Risk_Drisk"]
        )
        self.assertAlmostEqual(row["Carbon_Credit_Risk_CC"], expected_cc, places=5)

        # DMA weights sum to 1
        dma_sum = row["DMA_Weight_CART"] + row["DMA_Weight_XGB"] + row["DMA_Weight_NN"]
        self.assertAlmostEqual(dma_sum, 1.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
