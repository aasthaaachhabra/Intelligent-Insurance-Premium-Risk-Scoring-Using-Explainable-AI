"""
Generates aligned training data matching the mathematical formulation from the images:
1. Social Inflation Score: SI(t) = [L(t)*CPI(t-1)] / [L(t-1)*CPI(t)] - 1
2. Climate Risk Score: CR(t) = alpha_1*T_anom + alpha_2*P_var + alpha_3*E_freq
3. Carbon Credit Risk: CC(t) = beta_1*Q_score + beta_2*P_vol + beta_3*D_risk
4. Parametric Trigger: PT(t) = phi(theta(t)) * 1_{theta(t) >= t0}
5. Liquidity / Loss Ratio (LR) & Portfolio Stability / Sentiment (PS)
6. Composite Dynamic Risk Score: R(t) = rho^T C(t) = sum_{i=1}^6 rho_i * C_i(t)
7. Calibration of rho via NSGA-II Multi-Objective Optimization
8. Dynamic Model Averaging (DMA) Ensemble: EW-MSE tracking and softmax weighting
"""

import os
import shutil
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
    DynamicModelAveraging
)

def generate_and_align_data(
    base_csv_path: str = "P.R.I.M.A.-main/training_data.csv",
    output_csv_path: str = "P.R.I.M.A.-main/training_data.csv",
    weights_output_path: str = "P.R.I.M.A.-main/definitive_weights.npy",
    random_seed: int = 42
):
    print("=" * 70)
    print("Starting Alignment of Training Data with Mathematical Formulation")
    print("=" * 70)

    # 1. Read existing CSV
    if not os.path.exists(base_csv_path):
        raise FileNotFoundError(f"Base CSV not found: {base_csv_path}")

    # Backup original CSV if not already backed up
    backup_path = "P.R.I.M.A.-main/training_data_original_backup.csv"
    if not os.path.exists(backup_path):
        shutil.copyfile(base_csv_path, backup_path)
        print(f"Backed up original dataset to {backup_path}")

    df_base = pd.read_csv(backup_path)
    n_records = len(df_base)
    print(f"Loaded existing data with {n_records} records.")

    rng = np.random.RandomState(random_seed)

    # 2. Mathematical Components Generation
    # Round primary inputs first to ensure exact numerical consistency between saved columns and formulas
    # --- Component 1: Social Inflation Score (SI) ---
    cpi_base = 250.0
    cpi_drift = np.cumsum(rng.normal(0.002, 0.001, size=n_records))
    cpi_t = np.round(cpi_base * (1.0 + cpi_drift), 4)
    cpi_prev = np.roll(cpi_t, 1)
    cpi_prev[0] = cpi_base

    claim_severity_base = 15000.0
    severity_drift = np.cumsum(rng.normal(0.0035, 0.004, size=n_records))
    l_t = np.round(claim_severity_base * (1.0 + severity_drift), 2)
    l_prev = np.roll(l_t, 1)
    l_prev[0] = claim_severity_base

    si_t = np.round(SocialInflationModel.calculate_si(l_t, l_prev, cpi_t, cpi_prev), 6)

    # --- Component 2: Climate Risk Score (CR) ---
    county_temps = {
        'Fresno': 1.8, 'Kern': 2.0, 'Merced': 1.5, 'Stanislaus': 1.4,
        'Madera': 1.6, 'Colusa': 1.2, 'Tulare': 1.9, 'Glenn': 1.1,
        'Butte': 1.0, 'San Joaquin': 1.3, 'Other': 1.4
    }
    base_anom = df_base['County'].map(lambda c: county_temps.get(c, 1.4)).values
    t_anom = np.round(np.maximum(0.0, base_anom + rng.normal(0.0, 0.5, size=n_records)), 4)
    p_var = np.round(np.maximum(0.0, rng.gamma(shape=2.0, scale=0.8, size=n_records)), 4)
    e_freq = np.round(rng.poisson(lam=3.0, size=n_records).astype(float), 2)

    alpha_vec = np.array([0.40, 0.35, 0.25])
    crm = ClimateRiskModel(alpha=alpha_vec)
    cr_t = np.round(crm.calculate_cr(t_anom, p_var, e_freq), 6)

    # --- Component 3: Carbon Credit Risk (CC) ---
    q_score = np.round(rng.beta(2.0, 5.0, size=n_records), 4)
    p_vol = np.round(rng.beta(2.5, 4.0, size=n_records), 4)
    d_risk = np.round(rng.beta(1.5, 4.5, size=n_records), 4)

    beta_vec = np.array([0.30, 0.40, 0.30])
    ccm = CarbonCreditRiskModel(beta=beta_vec)
    cc_t = np.round(ccm.calculate_cc(q_score, p_vol, d_risk), 6)

    # --- Component 4: Parametric Trigger (PT) ---
    theta_t = np.round(np.maximum(0.0, rng.normal(8.0, 4.0, size=n_records)), 4)
    t0_threshold = 10.0
    slope_a = 0.75
    ptm = ParametricTriggerModel(threshold=t0_threshold, slope=slope_a, payout_mode="linear")
    pt_t = np.round(ptm.calculate_pt(theta_t), 6)
    pt_indicator = (theta_t >= t0_threshold).astype(int)

    # --- Component 5: Liquidity / Loss Ratio (LR) ---
    x_lr = np.round(np.clip(rng.normal(0.65, 0.15, size=n_records), 0.1, 1.8), 4)
    lrm = LiquidityLossRatioModel(mode="linear", scale=1.0)
    lr_t = np.round(lrm.calculate_lr(x_lr), 6)

    # --- Component 6: Portfolio Stability / Policy Sentiment (PS) ---
    x_ps = np.round(np.clip(rng.normal(0.70, 0.12, size=n_records), 0.05, 1.0), 4)
    psm = PortfolioStabilitySentimentModel(mode="normalized", scale=1.0)
    ps_t = np.round(psm.calculate_ps(x_ps), 6)

    # --- 3. Stack Component Vector C(t) in R^6 ---
    c_matrix = CompositeDynamicRiskScore.stack_components(
        si=si_t, cr=cr_t, cc=cc_t, pt=pt_t, lr=lr_t, ps=ps_t
    )
    print(f"Stacked component matrix C(t) shape: {c_matrix.shape}")

    # --- 4. Calibrate rho via NSGA-II Multi-Objective Optimization ---
    print("\nRunning NSGA-II Multi-Objective Calibration for rho on Simplex Delta...")
    # Use baseline premium rates as exposure/loss proxy
    losses_base = df_base['Premium_Rate_per_acre'].values / 100.0
    nsga2 = NSGA2Calibrator(
        c_matrix=c_matrix[:5000],  # Calibrate on representative cohort of 5000 for efficiency
        losses_base=losses_base[:5000],
        alpha_es=0.95,
        pop_size=40,
        n_gen=30,
        random_state=random_seed
    )
    pareto_weights, pareto_objs, rho_calibrated = nsga2.run()
    print("NSGA-II Calibration complete!")
    print(f"Number of Pareto-optimal solutions: {len(pareto_weights)}")
    print("Calibrated optimal compromise weights rho*:")
    comp_names = ['SI', 'CR', 'CC', 'PT', 'LR', 'PS']
    for name, w in zip(comp_names, rho_calibrated):
        print(f"  rho_{name:<2} = {w:.6f}")
    print(f"Sum of calibrated weights: {np.sum(rho_calibrated):.6f}")

    # Backup legacy weights if existing
    legacy_weights_path = "P.R.I.M.A.-main/definitive_weights_legacy_7.npy"
    if os.path.exists(weights_output_path) and not os.path.exists(legacy_weights_path):
        shutil.copyfile(weights_output_path, legacy_weights_path)
        print(f"Saved legacy 7-component weights to {legacy_weights_path}")

    # Save calibrated 6-component weights
    np.save(weights_output_path, rho_calibrated)
    if os.path.exists("definitive_weights.npy"):
        np.save("definitive_weights.npy", rho_calibrated)
    print(f"Saved calibrated weights to {weights_output_path}")

    # Compute composite dynamic risk score R(t) = rho^T C(t)
    cdrs = CompositeDynamicRiskScore(rho=rho_calibrated)
    r_t = cdrs.calculate_r(c_matrix)

    # --- 5. Dynamic Model Averaging (DMA) Simulation ---
    print("\nSimulating Dynamic Model Averaging (DMA) across time steps...")
    # Simulate true target observed claims p^obs in {0, 1}
    # Base probability driven by composite risk score R(t) and county rate
    norm_r = (r_t - np.min(r_t)) / (np.max(r_t) - np.min(r_t) + 1e-8)
    claim_prob_latent = np.clip(0.02 + 0.12 * norm_r, 0.01, 0.95)
    p_obs = rng.binomial(1, claim_prob_latent).astype(float)

    # 3 models: CART, XGBoost, Neural Network predictions
    pred_cart = np.clip(claim_prob_latent + rng.normal(0, 0.04, size=n_records), 0.0, 1.0)
    pred_xgb = np.clip(claim_prob_latent + rng.normal(0, 0.025, size=n_records), 0.0, 1.0)
    pred_nn = np.clip(claim_prob_latent + rng.normal(0, 0.03, size=n_records), 0.0, 1.0)

    # Sequential DMA tracking
    dma = DynamicModelAveraging(
        n_models=3,
        gamma=0.92,
        lambd=15.0,
        model_names=["CART", "XGBoost", "NeuralNet"]
    )

    dma_w_cart = np.zeros(n_records)
    dma_w_xgb = np.zeros(n_records)
    dma_w_nn = np.zeros(n_records)
    dma_p_hat = np.zeros(n_records)

    # Fast vector / iterative pass
    for t in range(n_records):
        preds_t = np.array([pred_cart[t], pred_xgb[t], pred_nn[t]])
        p_hat, weights, _ = dma.update(preds_t, p_obs[t], step=t)
        dma_w_cart[t] = weights[0]
        dma_w_xgb[t] = weights[1]
        dma_w_nn[t] = weights[2]
        dma_p_hat[t] = p_hat

    print("DMA simulation completed!")
    print(f"Final DMA model weights: CART={dma_w_cart[-1]:.4f}, XGB={dma_w_xgb[-1]:.4f}, NN={dma_w_nn[-1]:.4f}")

    # Dynamic premium = base county rate * (1 + 0.5 * R(t)) * (1 + 2.0 * dma_p_hat)
    dynamic_premium_series = np.round(
        df_base['Premium_Rate_per_acre'].values * (1.0 + 0.3 * (norm_r - 0.5)) * (1.0 + 1.2 * dma_p_hat),
        2
    )

    # --- 6. Assemble Full DataFrame ---
    df_aligned = pd.DataFrame({
        'Time_Step_t': np.arange(1, n_records + 1),
        'County': df_base['County'],
        'Premium_Rate_per_acre': df_base['Premium_Rate_per_acre'],
        # Social Inflation features
        'Claim_Severity_Lt': np.round(l_t, 2),
        'Claim_Severity_Lag_Lt_minus_1': np.round(l_prev, 2),
        'CPI_t': np.round(cpi_t, 4),
        'CPI_Lag_t_minus_1': np.round(cpi_prev, 4),
        'Social_Inflation_SI': np.round(si_t, 6),
        # Climate Risk features
        'Temp_Anomaly_Tanom': np.round(t_anom, 4),
        'Precip_Variability_Pvar': np.round(p_var, 4),
        'Extreme_Event_Freq_Efreq': np.round(e_freq, 2),
        'Climate_Risk_CR': np.round(cr_t, 6),
        # Carbon Credit Risk features
        'Carbon_Quality_Score_Qscore': np.round(q_score, 4),
        'Carbon_Price_Volatility_Pvol': np.round(p_vol, 4),
        'Carbon_Delivery_Risk_Drisk': np.round(d_risk, 4),
        'Carbon_Credit_Risk_CC': np.round(cc_t, 6),
        # Parametric Trigger features
        'Trigger_Metric_Theta': np.round(theta_t, 4),
        'Parametric_Threshold_t0': t0_threshold,
        'Parametric_Trigger_Indicator': pt_indicator,
        'Parametric_Payout_PT': np.round(pt_t, 6),
        # Liquidity & Portfolio features
        'Loss_Ratio_Raw_XLR': np.round(x_lr, 4),
        'Liquidity_Loss_Ratio_LR': np.round(lr_t, 6),
        'Policy_Sentiment_Raw_XPS': np.round(x_ps, 4),
        'Portfolio_Stability_PS': np.round(ps_t, 6),
        # Composite Dynamic Risk Score
        'Composite_Dynamic_Risk_R': np.round(r_t, 6),
        # DMA Model Predictions & Performance
        'Target_Observed_Claim_pobs': p_obs.astype(int),
        'Pred_CART': np.round(pred_cart, 4),
        'Pred_XGB': np.round(pred_xgb, 4),
        'Pred_NN': np.round(pred_nn, 4),
        'DMA_Weight_CART': np.round(dma_w_cart, 6),
        'DMA_Weight_XGB': np.round(dma_w_xgb, 6),
        'DMA_Weight_NN': np.round(dma_w_nn, 6),
        'DMA_Ensemble_Pred_phat': np.round(dma_p_hat, 6),
        'Dynamic_Premium_Calculated': dynamic_premium_series
    })

    # Save to output paths
    df_aligned.to_csv(output_csv_path, index=False)
    print(f"Saved aligned dataset with {len(df_aligned)} rows and {len(df_aligned.columns)} columns to {output_csv_path}")

    # Also save to root workspace if different
    root_csv = "training_data.csv"
    if root_csv != output_csv_path:
        df_aligned.to_csv(root_csv, index=False)
        print(f"Saved copy to {root_csv}")

    print("\nDataset alignment successfully completed!")
    return df_aligned, rho_calibrated

if __name__ == "__main__":
    generate_and_align_data()
