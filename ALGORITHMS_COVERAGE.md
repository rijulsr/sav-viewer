# SAV Viewer — coverage of the IBM SPSS Statistics Algorithms guide

The guide (1,460 pages) documents about 150 procedures across SPSS Base and all its add-on modules.
This file tracks which ones SAV Viewer implements. Results are checked against SciPy, statsmodels,
scikit-learn, lifelines and pingouin.

The guide is cited by title only; none of its text is reproduced here, and it is not part of this
repository. IBM and SPSS are trademarks of IBM Corp.; SAV Viewer is not affiliated with or endorsed
by IBM.

Known convention differences (all follow the SPSS guide, not the reference library):
Hotelling's trace F uses the guide's approximation (statsmodels uses McKeon's); ARIMA standard errors come
from the observed Hessian (statsmodels' default `oim` uses Harvey's analytic information); MIXED Satterthwaite
df use the observed Hessian, so a balanced between-subject test can show e.g. 238.014 instead of exactly 238.
EM in MVA starts from the guide's diagonal matrix but tests convergence on every covariance element and the means
(the guide's diagonal-only test stops after one pass from that start). Quantile regression is solved exactly by
linear programming; statsmodels' iterative QuantReg can land on a slightly different coefficient set with the same
or larger objective. Control-chart constants d2, d3 and c4 are computed exactly, so limits differ in the 4th digit from
tables that round them (A2 = 0.577, D4 = 2.114, 2.66 for individuals).
GLM Type III effects use unweighted cell means, so with unequal group sizes they differ from pingouin's
mixed_anova (which weights by group size).
Hedges' g uses the exact bias factor J and Var(g) = J²·Var(d) (statsmodels uses the 1 − 3/(4n − 9) approximation
and an n − 3.94 denominator, so its g and weights differ in the 3rd–4th digit). BCa bootstrap intervals use the
jackknife (up to 1,500 cases; above that, percentile intervals are shown with a note).
The guide's SPECTRA chapter stops after its first page, so window weights follow the standard definitions: Daniell is a
moving average of the periodogram; Tukey-Hamming, Tukey, Parzen and Bartlett use the spectral window of their lag window
(truncation = span / 2), evaluated at the Fourier frequencies and normalised to sum to one. NLR uses MINPACK's
Levenberg-Marquardt (as the guide); CNLR uses sequential quadratic programming (SLSQP) instead of NPSOL, which reaches
the same constrained optimum. VARCOMP Type I ANOVA enters fixed terms before random terms. MIPOOL pools the values as
displayed in each table (3–4 decimals), so pooled degrees of freedom can differ slightly from full-precision values.
GENLOG multinomial and logit models are fitted as Poisson models that include the fixed margins (this gives the
multinomial estimates and covariances); the normalizing constants are shown without standard errors, and the model
df of the analysis of dispersion follows the guide (f = parameters minus the dependent-only columns). ROC ANALYSIS
precision-recall curves join the points with straight lines (no interpolation). MVA regression uses pairwise means and
covariances, as the guide says; NPREDICTORS defaults to all other variables from syntax and to 4 in the dialog.

## Implemented

| Chapter | In SAV Viewer | Menu |
|---|---|---|
| FREQUENCIES, DESCRIPTIVES, EXAMINE (incl. K-S Lilliefors + Shapiro-Wilk) | earlier | Analyze > Descriptive statistics |
| CROSSTABS — chi-square, phi/V, CC, **gamma, tau-b, tau-c, Somers' d, Pearson/Spearman, eta, kappa, risk (OR/RR), McNemar / McNemar-Bowker** | extended in batch 1 | Analyze > Descriptive statistics > Crosstabs |
| MEANS, T TEST, ONEWAY (Welch, post hoc) | earlier | Analyze > Compare means |
| CORRELATIONS, NONPAR CORR | earlier | Analyze > Correlate |
| **PARTIAL CORR** | batch 1 | Analyze > Correlate > Partial |
| REGRESSION, LOGISTIC REGRESSION | earlier | Analyze > Regression |
| **CURVEFIT** (10 models) | batch 1 | Analyze > Regression > Curve estimation |
| **GLM / UNIANOVA** (Type III SS, ANCOVA, Levene, partial eta², EMMs, parameters) | batch 1 | Analyze > General linear model |
| RELIABILITY — alpha; **ICC (one-way, two-way mixed/random, consistency/absolute), Fleiss' kappa** | extended in batch 1 | Analyze > Scale |
| **WEIGHTED KAPPA** (linear, quadratic) | batch 1 | Analyze > Scale > Weighted kappa |
| **FACTOR** (PC, PAF, varimax, KMO/Bartlett, scree, saved scores) | batch 1 | Analyze > Dimension reduction |
| **QUICK CLUSTER** (SPSS initial-centre algorithm), **CLUSTER** (hierarchical, schedule, dendrogram) | batch 1 | Analyze > Classify |
| **DISCRIMINANT** (Wilks, Box's M, canonical functions, Fisher coefficients, classification) | batch 1 | Analyze > Classify |
| **KM** (Kaplan-Meier, log-rank/Breslow/Tarone-Ware, strata, pairwise, plots) | batch 1 | Analyze > Survival |
| **COXREG** (Breslow ties, categorical covariates, strata, survival/hazard plots) | batch 1 | Analyze > Survival |
| **ROC** (AUC, nonparametric SE, CI, coordinates, Youden cut-off) | batch 1 | Analyze > ROC curve |
| **ROC ANALYSIS** comparing areas under ROC curves: paired test variables (DeLong covariance) or independent groups (two values, midpoint or cut point; nonparametric or bi-negative exponential SE); Gini index, K-S statistic, ROC and precision-recall curves | batch 6 | Analyze > ROC analysis (compare curves) |
| **POWER** — means (one-sample, independent, related), one-way ANOVA, Pearson/Spearman/partial correlation, proportions (one-sample, independent) | batch 1 | Analyze > Power analysis |
| NPAR TESTS — chi-square, K-S, Mann-Whitney, Kruskal-Wallis, Wilcoxon, Friedman; **binomial, runs, sign, McNemar, Cochran's Q, Kendall's W, median test** | extended in batch 1 | Analyze > Nonparametric tests |
| **RANK** (rank, NTILES, %, fractional, normal/proportion scores, Savage, ties) | batch 1 | Transform > Rank cases |
| **RMV** (series mean, nearby mean/median, interpolation, trend) | batch 1 | Transform > Replace missing values |
| **CREATE** (diff, lag, lead, cumulative sum, moving averages, running median) | batch 1 | Transform > Create time series |
| SAMPLE, ERROR BARS, Weight cases | earlier | Data / Graphs |
| **PPLOT** (P-P and Q-Q, detrended Q-Q; normal, exponential, uniform, lognormal; Blom/Rankit/Tukey/VW) | batch 2 | Analyze > Descriptive statistics |
| **PLUM** ordinal regression (logit, probit, cloglog, nloglog, cauchit; fit, pseudo R², test of parallel lines) | batch 2 | Analyze > Regression > Ordinal |
| **NOMREG** multinomial logistic (likelihood-ratio tests, AIC/BIC, Exp(B), classification) | batch 2 | Analyze > Regression > Multinomial logistic |
| **GENLIN** (normal, Poisson, negative binomial fixed or estimated k, gamma, inverse Gaussian, binomial; Type III Wald tests, scale by ML/Pearson/deviance, saved predictions and residuals) | batch 2 | Analyze > Generalized linear models |
| **GLM multivariate** (Pillai, Wilks, Hotelling, Roy; Box's M; univariate tests per dependent) | batch 2 | Analyze > General linear model > Multivariate |
| **GLM repeated measures** (multivariate tests, Mauchly, Greenhouse-Geisser / Huynh-Feldt / lower bound, contrasts, between-subject effects) | batch 2 | Analyze > General linear model > Repeated measures |
| **MIXED** (REML/ML; random effects VC, ID, DIAG, UN; repeated CS, AR1, DIAG, UN; Type III F with Satterthwaite df; information criteria; covariance parameters with Wald Z) | batch 2 | Analyze > Mixed models > Linear |
| **SURVIVAL** life tables (hazard, density, SEs, median, Wilcoxon-Gehan comparison, plots) | batch 2 | Analyze > Survival > Life tables |
| **ACF / PACF** (independence or Bartlett SE, Box-Ljung), **CCF** | batch 2 | Analyze > Forecasting |
| **SEASON** (multiplicative / additive; saves ERR, SAS, SAF, STC) | batch 2 | Analyze > Forecasting |
| **EXSMOOTH** (all 12 models NN…DM with SPSS initial values; grid search) | batch 2 | Analyze > Forecasting |
| **ARIMA** (p,d,q)(sp,sd,sq) with constant and log option; exact maximum likelihood; saves FIT, ERR, LCL, UCL, SEP | batch 2 | Analyze > Forecasting |
| **MVA** missing value analysis (univariate statistics and extremes, separate-variance t tests, tabulated patterns, listwise / pairwise / EM estimates, Little's MCAR test, save EM-imputed values; batch 6: regression method with forward-stepwise predictors and residual / normal / t / no error term, save regression-imputed values) | batch 3, 6 | Analyze > Missing value analysis |
| **PROBIT** (probit / logit, log10 or ln dose, grouping factor, natural response fixed or estimated, Pearson and parallelism tests, Fieller fiducial limits, relative median potency) | batch 3 | Analyze > Regression > Probit |
| **WLS** weight estimation (power search by log-likelihood, or a weight variable; saves the weight) | batch 3 | Analyze > Regression > Weight estimation |
| **2SLS** two-stage least squares (coefficient correlations, saves fit and error) | batch 3 | Analyze > Regression > Two-stage least squares |
| **QUANTILE REGRESSION** (exact linear-programming solution, several quantiles, IID / non-IID standard errors with Bofinger or Hall-Sheather bandwidth, pseudo R², coefficient-by-quantile plots) | batch 3 | Analyze > Regression > Quantile |
| **RATIO STATISTICS** (mean, median and weighted mean with CIs, AAD, COD, PRD, PRB with CI, mean / median centered COV, coefficients of concentration) | batch 3 | Analyze > Descriptive statistics > Ratio statistics |
| **SPCHART** control charts (X-bar & R, X-bar & s, individuals & moving range, p, np, c, u; unequal subgroup sizes; 3-sigma and run rules; Cp, CpK, CpM, Pp, PpK and related indices) | batch 3 | Analyze > Quality control > Control charts |
| **BOOTSTRAP** (simple or stratified case resampling that honours weights and split files; applied to the next procedure; bias, SE, percentile or BCa intervals for every estimate in its tables; seed) | batch 4 | Analyze > Bootstrap |
| **META CONTINUOUS / META BINARY** (Hedges' g, Cohen's d, Glass's delta, mean difference, log OR, log RR, RD, Peto OR; fixed effect by inverse variance, Mantel-Haenszel or Peto; random effects with REML, ML, DL, EB, HS, HE, SJ; Knapp-Hartung; Q, H², I² with CIs, τ², prediction interval; forest plot) | batch 4 | Analyze > Meta analysis |
| **META REGRESSION** (covariates and factors, fixed or random effects, Knapp-Hartung, moderator test, residual Q / I² / H², R²; bubble plot) | batch 4 | Analyze > Meta analysis > Meta-regression |
| **MEDIATE** counterfactual mediation (continuous or binary mediator and outcome, exposure × mediator interaction, covariates; CDE, NDE, NIE, TE, PIE, INTref, INTmed, PE, TDE, PAI, proportions; odds ratios and excess relative risks for binary outcomes; delta-method and bootstrap CIs) | batch 4 | Analyze > Regression > Mediation |
| **HILOGLINEAR** (iterative proportional fitting, K-way and higher-order tests, partial associations, saturated parameter estimates, backward elimination, cell weights, residuals) | batch 4 | Analyze > Loglinear > Model selection |
| **GENLOG** Poisson loglinear models (custom design, cell structure / structural zeros, parameter estimates, standardized, adjusted and deviance residuals); batch 6: multinomial loglinear and multinomial logit models (`GENLOG y BY a b`) with analysis of dispersion (entropy, concentration) and measures of association | batch 4, 6 | Analyze > Loglinear > General |
| **CORRESPONDENCE** (chi-square distance, symmetrical / principal / row / column / custom normalization, inertia summary, row and column overviews with contributions, biplot) | batch 4 | Analyze > Dimension reduction > Correspondence analysis |
| **NLR / CNLR** nonlinear regression (any model expression, starting values, linear or nonlinear constraints, asymptotic and bootstrap standard errors, correlations, ANOVA with R², saves predicted values, residuals and derivatives) | batch 5 | Analyze > Regression > Nonlinear |
| **SPECTRA** (Fourier coefficients, periodogram, spectral density with Tukey-Hamming, Tukey, Parzen, Bartlett, Daniell windows; cross-spectral analysis: co- and quadrature spectra, amplitude, squared coherency, phase, gain) | batch 5 | Analyze > Forecasting > Spectral analysis |
| **PROXIMITIES** (between cases or variables; 8 interval, 2 count and 27 binary measures; standardization by variable or case; absolute / reverse / rescale transforms) | batch 5 | Analyze > Correlate > Distances |
| **Distance correlation** (DCOR: Székely–Rizzo distance correlation, permutation test, bias-corrected version) | batch 5 | Analyze > Correlate > Distance correlation |
| **OPTIMAL BINNING** (MDLP supervised discretization with equal-frequency pre-binning, equal-frequency binning, sparse-bin merging, model entropy, saves binned variables) | batch 5 | Transform > Optimal binning |
| **VARCOMP** variance components (MINQUE(0), MINQUE(1), ML, REML with asymptotic covariance and iteration history, ANOVA Type I / III with expected mean squares) | batch 5 | Analyze > General linear model > Variance components |
| **MULTIPLE IMPUTATION** (automatic, FCS or monotone; linear regression, predictive mean matching, logistic regression; range and rounding constraints; missing-value and imputation summaries; convergence plots; saves stacked imputed data) | batch 5 | Analyze > Multiple imputation |
| **Pooling** (MIPOOL: any later analysis runs on each imputation; estimates with standard errors pooled by Rubin's rules with df, FMI, RIV, relative efficiency; other statistics averaged) | batch 5 | Analyze > Multiple imputation > Pool analyses |
| **POWER** for univariate linear regression (fixed and random predictors), one-sample binomial (exact enumeration or normal approximation with continuity correction) and related proportions (McNemar) | batch 5 | Analyze > Power analysis |
| **CTABLES** custom tables (nesting and stacking, categorical and scale variables, counts, row / column / table %, means and other summaries, totals, chi-square test, column proportion and column mean comparisons with Bonferroni) | batch 4 | Analyze > Tables > Custom tables |

## Planned next (feasible in this app)

Every procedure in the guide outside the add-on modules listed below is now covered.

## Out of scope for now (large add-on modules)

Complex Samples (CSDESCRIPTIVES, CSTABULATE, CSGLM, CSLOGISTIC, CSORDINAL, CSCOXREG, CSSELECT),
Bayesian procedures (BAYES ANOVA / CORRELATION / INDEPENDENT / LOGLINEAR / ONESAMPLE / REGRESSION /
REPEATED), neural networks (MLP, RBF), TREE, Ensembles / Linear modeling / ADP / SELECTPRED, KNN,
NAIVE BAYES, TWOSTEP CLUSTER, DETECTANOMALY, Optimal scaling (CATPCA, CATREG, OVERALS, HOMALS, PRINCALS,
ANACOR, MULTIPLE CORRESPONDENCE), ALSCAL / PROXSCAL, CONJOINT / ORTHOPLAN, GENLINMIXED, TSMODEL /
AIM / Temporal Causal Modeling / VAR, Spatial procedures, Simulation.
These can be added later on request; each is a substantial piece of work.
