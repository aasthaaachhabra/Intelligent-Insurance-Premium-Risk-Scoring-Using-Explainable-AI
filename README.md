# P.R.I.M.A.
## Premium Risk Indexing and Modelling for Agriculture
### Mathematical Formulation & Dynamic Model Averaging (DMA) Framework

> **A mathematically rigorous, data-driven framework for dynamic, explainable, and multi-objective crop insurance risk assessment and pricing.**

App Link: [https://primainsurance.streamlit.app/](https://primainsurance.streamlit.app/)

---

## 1. Overview & Mathematical Alignment

P.R.I.M.A. (**Premium Risk Indexing and Modelling for Agriculture**) replaces static actuarial pricing with an adaptive, multi-factor framework directly aligned with actuarial science and mathematical formulations.

The system integrates:
1. **Social Inflation Modeling ($SI$)**
2. **Climate Risk Scoring ($CR$)**
3. **Carbon Credit Risk Indexing ($CC$)**
4. **Parametric Triggers ($PT$)**
5. **Liquidity / Loss Ratio ($LR$) & Portfolio Stability ($PS$)**
6. **Composite Dynamic Risk Vector $\mathbf{C}(t)$ & Score $R(t)$**
7. **Multi-Objective Optimization (NSGA-II) for Simplex Weight Calibration $\rho^*$**
8. **Dynamic Model Averaging (DMA)** with Exponentially-Weighted Mean Squared Error (EW-MSE) and Softmax Ensemble Weighting

---

## 2. Complete Mathematical Formulations

### 2.1 Social Inflation Score ($SI$)
*Reference: `IMG-20260928-WA0009.jpg`*

Let $L(t)$ be the aggregate claim severity index (or average claim size) at time $t$, and $CPI(t)$ the Consumer Price Index. The Social Inflation Score measures claims inflation relative to general consumer price inflation:

$$SI(t) = \frac{L(t)/L(t-1)}{CPI(t)/CPI(t-1)} - 1 = \frac{L(t) \cdot CPI(t-1)}{L(t-1) \cdot CPI(t)} - 1$$

- $SI(t) > 0$: Claim severity is escalating faster than general macroeconomic inflation.
- $SI(t) < 0$: Claim severity growth is below general inflation.

---

### 2.2 Climate Risk Score ($CR$)
*Reference: `IMG-20260928-WA0010.jpg`*

Let the climate feature vector be:

$$z(t) := (T_{\text{anom}}(t), P_{\text{var}}(t), E_{\text{freq}}(t))^T \in \mathbb{R}^3$$

where:
- $T_{\text{anom}}(t)$: Temperature anomaly (deviation from historical baseline temperature)
- $P_{\text{var}}(t)$: Precipitation variability
- $E_{\text{freq}}(t)$: Extreme weather event frequency (frost days, heat stress days)

With parameter vector $\alpha = (\alpha_1, \alpha_2, \alpha_3)^T$:

$$CR(t) = \alpha^T z(t) = \alpha_1 T_{\text{anom}}(t) + \alpha_2 P_{\text{var}}(t) + \alpha_3 E_{\text{freq}}(t)$$

---

### 2.3 Carbon Credit Risk ($CC$)
*Reference: `IMG-20260928-WA0006.jpg`*

Let the carbon credit risk feature vector be:

$$y(t) := (Q_{\text{score}}(t), P_{\text{vol}}(t), D_{\text{risk}}(t))^T \in \mathbb{R}^3$$

where:
- $Q_{\text{score}}(t)$: Carbon credit quality score / offset integrity deficit
- $P_{\text{vol}}(t)$: Carbon credit price volatility
- $D_{\text{risk}}(t)$: Delivery / permanence / reversal risk

With parameter vector $\beta = (\beta_1, \beta_2, \beta_3)^T$:

$$CC(t) = \beta^T y(t) = \beta_1 Q_{\text{score}}(t) + \beta_2 P_{\text{vol}}(t) + \beta_3 D_{\text{risk}}(t)$$

---

### 2.4 Parametric Trigger ($PT$)
*Reference: `IMG-20260928-WA0007.jpg`*

Let $\theta(t)$ be the trigger metric (e.g., cumulative frost hours, heat degree days, drought deficit) and $t_0$ the contract threshold. With indicator $\mathbf{1}_{\{\theta(t) \ge t_0\}}$, the parametric payout/risk is:

$$PT(t) = \phi(\theta(t)) \mathbf{1}_{\{\theta(t) \ge t_0\}}$$

where $\phi : \mathbb{R} \to \mathbb{R}_+$ is a deterministic payout mapping (e.g., linear $\phi(\theta) = a(\theta - t_0)$ or tiered).

---

### 2.5 Liquidity / Loss Ratio ($LR$) & Portfolio Stability / Sentiment ($PS$)
*Reference: `IMG-20260928-WA0007.jpg`*

Treat these as measurable scalar functions of observable data:

$$LR(t) = \ell(X_{LR}(t)), \quad PS(t) = s(X_{PS}(t))$$

where $\ell, s$ are chosen/learned mappings representing rolling liquidity coverage ratio, moving-average loss ratio, or policy sentiment/stability indices.

---

### 2.6 Composite Dynamic Risk Score ($R(t)$)
*Reference: `IMG-20260928-WA0011.jpg`*

Stack the 6 risk components into a single vector:

$$\mathbf{C}(t) := (SI(t), CR(t), CC(t), PT(t), LR(t), PS(t))^T \in \mathbb{R}^6$$

The composite dynamic risk score is defined as:

$$R(t) = \rho^T \mathbf{C}(t) = \sum_{i=1}^6 \rho_i C_i(t)$$

where $\rho = (\rho_1, \dots, \rho_6)^T \in \Delta$ is a convex combination ($\sum_{i=1}^6 \rho_i = 1$, $\rho_i \ge 0$).

---

### 2.7 Multi-Objective Optimization via NSGA-II
*Reference: `IMG-20260928-WA0008.jpg`*

Weight selection for $\rho$ is formalized as a multi-objective optimization problem:

$$\min_{\rho \in \mathcal{S}} F(\rho) = (f_1(\rho), \dots, f_K(\rho))$$

where $\mathcal{S} = \Delta$ (probability simplex) or $\mathcal{S} = \{\rho \ge 0\}$, and objectives include:
- $f_1(\rho) = ES_\alpha(L^\rho)$: Expected Shortfall (CVaR) at tail level $\alpha$ (e.g., $\alpha = 0.95$) of portfolio losses $L^\rho$ induced by score $R$.
- $f_2(\rho) = \mathbb{E}[R(t)]$: Expected risk score (or capital cost).
- $f_3(\rho) = \text{Var}(R(t))$: Score volatility.
- $f_4(\rho) = \text{Cost}(\rho)$: Hedging / capital allocation cost.

The Non-dominated Sorting Genetic Algorithm II (**NSGA-II**) approximates the Pareto-optimal frontier:

$$\mathcal{P}^* \approx \{\rho \in \mathcal{S} : \nexists \tilde{\rho} \in \mathcal{S} \text{ s.t. } F(\tilde{\rho}) \le F(\rho) \text{ and } F(\tilde{\rho}) \ne F(\rho)\}$$

The compromise solution $\rho^*$ is selected via an Achievement Scalarization Function (ASF).

---

### 2.8 Dynamic Model Averaging (DMA Ensemble)
*Reference: `IMG-20260928-WA0012.jpg`*

Let $M$ predictive models produce predictions $p^{(m)}(t)$ for the observed target $p^{\text{obs}}(t) \in \{0, 1\}$.
1. **Instantaneous Squared Error:**
   $$SE_m(t) = (p^{(m)}(t) - p^{\text{obs}}(t))^2$$

2. **Exponentially-Weighted Mean Squared Error (EW-MSE):**
   $$MSE_m(t) = \gamma MSE_m(t-1) + (1-\gamma) SE_m(t), \quad MSE_m(0) \ge 0, \gamma \in [0, 1)$$

3. **Numerically Stable Inverse-Error Softmax Weights:**
   $$w_m(t) = \frac{\exp(-\lambda (MSE_m(t) - \min_j MSE_j(t)))}{\sum_{j=1}^M \exp(-\lambda (MSE_j(t) - \min_k MSE_k(t)))}$$
   where $\lambda > 0$ controls sensitivity, and $\gamma$ controls memory.

4. **DMA Ensemble Prediction:**
   $$\hat{p}(t) = \sum_{m=1}^M w_m(t) p^{(m)}(t)$$

---

## 3. Dataset Alignment (`training_data.csv`)

The dataset comprises **37,671 policy records** aligned with all 34 mathematical and actuarial features:

| Category | Columns | Mathematical Variable |
| :--- | :--- | :--- |
| **Index & Benchmark** | `Time_Step_t`, `County`, `Premium_Rate_per_acre` | $t$, County, Actuarial Benchmark |
| **Social Inflation** | `Claim_Severity_Lt`, `Claim_Severity_Lag_Lt_minus_1`, `CPI_t`, `CPI_Lag_t_minus_1`, `Social_Inflation_SI` | $L(t), L(t-1), CPI(t), CPI(t-1), SI(t)$ |
| **Climate Risk** | `Temp_Anomaly_Tanom`, `Precip_Variability_Pvar`, `Extreme_Event_Freq_Efreq`, `Climate_Risk_CR` | $T_{\text{anom}}, P_{\text{var}}, E_{\text{freq}}, CR(t)$ |
| **Carbon Credit Risk** | `Carbon_Quality_Score_Qscore`, `Carbon_Price_Volatility_Pvol`, `Carbon_Delivery_Risk_Drisk`, `Carbon_Credit_Risk_CC` | $Q_{\text{score}}, P_{\text{vol}}, D_{\text{risk}}, CC(t)$ |
| **Parametric Trigger**| `Trigger_Metric_Theta`, `Parametric_Threshold_t0`, `Parametric_Trigger_Indicator`, `Parametric_Payout_PT` | $\theta(t), t_0, \mathbf{1}_{\{\theta \ge t_0\}}, PT(t)$ |
| **Liquidity & Stability** | `Loss_Ratio_Raw_XLR`, `Liquidity_Loss_Ratio_LR`, `Policy_Sentiment_Raw_XPS`, `Portfolio_Stability_PS` | $X_{LR}, LR(t), X_{PS}, PS(t)$ |
| **Composite Score** | `Composite_Dynamic_Risk_R` | $R(t) = \rho^T \mathbf{C}(t)$ |
| **DMA Ensemble** | `Target_Observed_Claim_pobs`, `Pred_CART`, `Pred_XGB`, `Pred_NN`, `DMA_Weight_CART`, `DMA_Weight_XGB`, `DMA_Weight_NN`, `DMA_Ensemble_Pred_phat`, `Dynamic_Premium_Calculated` | $p^{\text{obs}}, p^{(m)}, w_m(t), \hat{p}(t), \text{Premium}$ |

---

## 4. Repository Structure

```text
project-sem9/
│
├── mathematical_formulation.py      # Core mathematical formulation classes (SI, CR, CC, PT, LR, PS, R, NSGA-II, DMA)
├── generate_aligned_training_data.py # Script generating and validating 34-column training data
├── test_mathematical_formulation.py # 9-part comprehensive unit & formula test suite
├── app.py                           # Streamlit business & risk modeling application
├── requirements.txt                 # Project dependencies
│
├── training_data.csv                # Aligned training dataset (37,671 rows x 34 columns)
├── training_data_original_backup.csv# Preserved historical backup
├── definitive_weights.npy           # Calibrated 6-component Pareto weights rho*
├── definitive_weights_legacy_7.npy  # Legacy 7-component weight backup
├── cart_model.joblib                # Trained CART Decision Tree model
├── xgb_model.joblib                 # Trained XGBoost model
├── nn_model.keras                   # Trained Neural Network model
├── preprocessor.joblib              # ColumnTransformer preprocessing pipeline
└── context_data.joblib              # Model metadata & feature definitions
```

---

## 5. Verification and Running

### 5.1 Run Mathematical Verification Tests
```bash
python test_mathematical_formulation.py
```
Outputs:
```text
test_01_social_inflation_score ... ok
test_02_climate_risk_score ... ok
test_03_carbon_credit_risk ... ok
test_04_parametric_trigger ... ok
test_05_liquidity_and_sentiment ... ok
test_06_composite_dynamic_risk_score ... ok
test_07_nsga2_calibrator ... ok
test_08_dynamic_model_averaging ... ok
test_09_aligned_dataset_verification ... ok

----------------------------------------------------------------------
Ran 9 tests in 0.275s

OK
```

### 5.2 Re-generate / Re-align Dataset & NSGA-II Weights
```bash
python generate_aligned_training_data.py
```

### 5.3 Launch the Interactive Streamlit Application
```bash
streamlit run app.py
```
