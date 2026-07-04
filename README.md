# Expert Thermal / XThermal — AI/ML Founding Engineer Assessment

**Candidate:** Anirudh  
**Role:** Founding Engineer Intern (AI/ML)  
**Date:** July 2026  
**Focus:** Physics-Informed AI, ML Surrogate Modeling, Agentic Workflows, & Full-Stack Product Integration  

---

## 📌 Executive Overview
This repository contains the complete technical assessment deliverable for the **Founding Engineer Intern (AI/ML)** role at **Expert Thermal / XThermal**. 

As the sole AI/ML Engineer during this foundational growth phase, taking ownership of the web platform and delivering a high-impact AI demo for investors requires bridging three critical domains: **Thermal Physics & CAE Numerical Modeling**, **State-of-the-Art Machine Learning & Surrogate Architectures**, and **End-to-End Product Workflow Integration**.

---

## 📂 Repository Structure & Quick Links

| File / Deliverable | Description |
| :--- | :--- |
| 📄 **[`XThermal_Assessment_Report.md`](XThermal_Assessment_Report.md)** | **Primary Executive Submission**: Comprehensive written report covering physical equations, discrepancy audits, ML surrogate benchmarking ($R^2 > 0.999$), Spearman correlation, and 4 production-ready AI feature specifications. |
| 📓 **[`XThermal_AIML_Assessment.ipynb`](XThermal_AIML_Assessment.ipynb)** | **Interactive Presentation Notebook**: An end-to-end Jupyter Notebook combining executable Python code, LaTeX formulas, data tables, and narrative explanations. |
| 🐍 **[`heat_sink_model.py`](heat_sink_model.py)** | **Standalone CAE Python Engine**: Parametric 1D thermal resistance solver, Latin Hypercube Sampling (LHS) DoE generator, multi-output ML training pipeline, and automated plotting suite. |
| 🛠️ **[`create_notebook.py`](create_notebook.py)** | **Automated Notebook Builder**: Python automation script that programmatically compiles the Jupyter Notebook from source code and markdown blocks. |
| 📊 **[`thermal_sweep_dataset.csv`](thermal_sweep_dataset.csv)** | **5,000-Sample LHS Dataset**: Uniformly distributed design evaluations across $\text{TDP}$ ($30\text{--}250\text{W}$), Air Velocity ($0.5\text{--}15\text{m/s}$), and TIM Conductivity ($1\text{--}12\text{W/m}\cdot\text{K}$). |
| 🖼️ **`plot1_...` to `plot4_...png`** | **High-Resolution Engineering Plots**: Presentation-grade visual plots capturing parameter sensitivity, surrogate 1:1 parity, Spearman correlation matrices, and 2D design space contours. |

---

## 🌟 Key Technical Highlights & Achievements

### 1. Rigorous Physics & Discrepancy Audit (Task 1)
- **Auditing Assumptions**: Identified and documented two critical engineering discrepancies between the baseline script ($R_{jc}=0.2^\circ\text{C/W}$, no base conduction) and reference analytical reports ($R_{jc}=0.1^\circ\text{C/W}$, $R_{cond} \approx 0.0063^\circ\text{C/W}$)—demonstrating senior-level CAE verification habits.
- **Latin Hypercube Sampling (LHS)**: Executed $N=5,000$ uniformly projected evaluations across 3D parameter space to densely capture sharp non-linear aerodynamic transitions (e.g., laminar-to-turbulent flow transition at $Re = 2300$, $\sim 3.1\text{ m/s}$).

### 2. Multi-Output ML Surrogate Benchmarking ($R^2 > 0.999$)
Wrapped all machine learning architectures in `MultiOutputRegressor` to prevent high-variance target variables ($T_j \sim 300^\circ\text{C}$) from overshadowing low-variance physical properties ($R_{total} \sim 0.5^\circ\text{C/W}$):
- **Gradient Boosting Regressor**: Best-in-class precision ($R^2 > 0.9995$, $\text{MAE} < 0.0004^\circ\text{C/W}$ for resistance and $< 0.30^\circ\text{C}$ for junction temp), mastering sharp piecewise convective scaling laws ($Re^{1/3}$ vs. $Re^{0.8}$).
- **Random Forest Regressor**: Exceptional stability ($R^2 > 0.9990$), providing robust ensemble Gini importance metrics.
- **Deep Neural Network (MLP)**: Achieved $R^2 > 0.9570$ on resistance and $> 0.9996$ on junction temperature—proving continuous differentiability and laying the groundwork for **Physics-Informed Neural Networks (PINNs)**.

### 3. Spearman Rank vs. Pearson Linear Correlation
- Proved why standard linear Pearson correlation ($r = -0.81$) underestimates the impact of air velocity due to the hyperbolic inverse power law of convective resistance ($R_{conv} \propto V_{air}^{-0.8}$).
- Using **Spearman Rank Correlation ($\rho = -0.95$)** and **Random Forest Gini Importance ($93.0\%$)**, proved mathematically that approach air velocity ($V_{air}$) is the dominant aerodynamic governor of heat sink performance, while TIM conductivity ($6.9\%$) exhibits asymptotic diminishing returns above $6\text{ W/m}\cdot\text{K}$, and $\text{TDP}$ ($0.03\%$) has zero effect on thermal resistance (a purely geometric/aerodynamic property).

### 4. Product AI Roadmap & 4 Feature Specifications (Tasks 2 & 3)
Formulated authoritative frameworks contrasting standalone AI models against integrated product workflows, accompanied by four concrete AI features designed to differentiate XThermal's web platform:
1. **Real-Time 3D Thermal Field Surrogate Predictor** (FNOs / PINNs replacing multi-hour CFD meshes with $<16\text{ms}$ browser inference).
2. **Intelligent TIM & Geometry Assistant** (Proactive UI copilot preventing thermal throttling and material overspending).
3. **Conversational Technical Report Generator** (LLM + RAG + Workflow AI compiling JEDEC-compliant PDF reports with $100\%$ numerical faithfulness guarantees).
4. **Autonomous Agentic Design Optimization Loop** (Bayesian Optimization + ML surrogates exploring $10,000+$ geometries per second to return Pareto-optimal CAD models).

---

## 🛠️ How to Run Locally

### Prerequisites
Ensure you have Python 3.10+ installed along with the required scientific computing libraries:
```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn jupyter
```

### 1. Run the Standalone CAE Simulation Engine
To regenerate the 5,000-sample LHS dataset, train all ML surrogate models, print benchmark tables, and export all high-resolution plots:
```bash
python heat_sink_model.py
```

### 2. Launch the Interactive Jupyter Notebook
To view and interact with the presentation notebook:
```bash
jupyter notebook XThermal_AIML_Assessment.ipynb
```

### 3. Regenerate the Jupyter Notebook Programmatically
If you make modifications to the codebase or equations, regenerate the `.ipynb` file automatically:
```bash
python create_notebook.py
```

---
*Prepared by Anirudh for Expert Thermal / XThermal.*
