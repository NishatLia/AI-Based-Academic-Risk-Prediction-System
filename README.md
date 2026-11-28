# AI-Based Early Academic Risk Prediction System

**Project title:** An AI-Based Early Academic Risk Prediction System: Personalized Learning Recommendations for Undergraduate Students  
**Researcher:** Nishat Tasnim Lia  
**Affiliation:** Department of Computer Science and Engineering, Daffodil International University  
**Project stage:** Research prototype / Phase 1

## Overview

This project is a research prototype that accepts nine academic-behaviour inputs and generates:

1. An academic risk category based on a model trained with current-CGPA-derived labels.
2. Rule-based personalized learning recommendations.
3. An exploratory estimate of students' self-reported Expected SGPA.

The application is intended for academic demonstration and research discussion. It is not an official university grading system and must not be used as the sole basis for academic decisions.

## Important research limitations

- The risk model learns a proxy category based on supervisor-approved Current CGPA thresholds (High: below 2.50; Moderate: 2.50–3.24; Low: 3.25–4.00). It is not a validated prediction of a future academic outcome.
- The exploratory SGPA regressor was trained on 178 self-reported Expected SGPA responses. It estimates students' stated expectations, not their actual current-semester final SGPA.
- The reported exploratory regression performance is weak (MAE approximately 0.47; R² approximately 0.04). The displayed estimate range is estimate ± held-out MAE and is not a calibrated confidence interval.
- Actual current-semester final-SGPA prediction requires historical survey features linked to students' actual final SGPA outcomes.
- Recommendation rules are a prototype and have not yet been validated for their effectiveness.

## Repository structure

```text
.
├── streamlit_app.py
├── Lia_FYDP_Simplified_Student_App.py
├── requirements.txt
├── README.md
├── DEMO_VIDEO_SCRIPT.md
├── .gitignore
└── models/
    ├── Lia_FYDP_Reduced_Input_Risk_Model.joblib
    └── Lia_FYDP_Reduced_Input_Expected_SGPA_Model.joblib
```

## Run locally (web application)

Python 3.12 is recommended. Open a terminal in the project folder and run:

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
py -m streamlit run streamlit_app.py
```

Streamlit will show a local URL (usually `http://localhost:8501`) in the terminal/browser.

## Run the original desktop application

Keep the two model files in the same folder as `Lia_FYDP_Simplified_Student_App.py`, then run the Python file using Python IDLE (F5). The web app instead reads models from the `models/` folder.

## Deploy as a Live Demo

1. Create a GitHub repository and upload the contents of this project folder.
2. Confirm that the repository contains `streamlit_app.py`, `requirements.txt`, and the `models/` folder.
3. Sign in to Streamlit Community Cloud with GitHub and authorize repository access.
4. Choose **Create app**, select this repository, branch `main`, and main file path `streamlit_app.py`.
5. Deploy. After successful deployment, Streamlit will provide a shareable `*.streamlit.app` URL.

Do not enter a guessed URL in the university portal. Submit the actual URL generated after deployment.

## Data privacy and responsible publication

- The raw survey workbook and any row-level student data are intentionally excluded.
- Never upload student names, IDs, email addresses, raw survey responses, credentials, API keys, or private university documents.
- The trained model files are included for reproducibility and deployment. Before making this repository public, obtain explicit supervisor/department approval to publish these derived model artifacts. If approval is not granted, keep the repository private and ask the supervisor whether a public code-only repository is acceptable.
- Use fictional/sample inputs in public demos and recordings.

## Model compatibility

The supplied serialized models were created with scikit-learn 1.8.0. The pinned dependency in `requirements.txt` preserves that version for model loading. Do not silently change the scikit-learn version or suppress version warnings; retrain and validate models if the environment must change.

## Researcher profile

Google Scholar profile: to be added after profile creation and publication records are available.
