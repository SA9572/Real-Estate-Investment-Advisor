<<<<<<< HEAD

# Real Estate Investment Advisor

## real_estate_investment_advisor/

real_estate_investment_advisor/
├── data/
│   ├── raw/
│   │   └── india_housing_prices.csv
│   ├── interim/
│   └── processed/
│       └── housing_processed.csv
│
├── artifacts/
│   ├── preprocessing/
│   │   ├── preprocessor.pkl          # ColumnTransformer (scaler + encoder)
│   │   ├── feature_columns.json
│   │   └── metadata.json
│   ├── models/
│       ├── classifier.pkl            # Good_Investment model
│       ├── regressor.pkl             # Future_Price_5Y model
│       └── model_info.json
│   └── reports/
│       ├── eda_report.html
│       └── metrics_summary.json
│
├── notebooks/
│   ├── 01_data_preprocessing_eda.ipynb
│   └── 02_feature_engineering_and_modeling.ipynb
│   # (inside you experiment; final logic lives in src/)
│
├── src/
│   ├── __init__.py
│   ├── config.py          # paths, constants, MLflow settings, random_state
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logger.py      # project-wide logging
│   │   ├── io_utils.py    # save/load pkl, json, csv
│   │   └── mlflow_utils.py# helpers to log runs, metrics, params, models
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_data.py       # load raw/processed datasets
│   │   ├── preprocess.py      # handle missing values, duplicates, basic cleaning
│   │   └── split_data.py      # train/test split, save to data/processed/
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── build_features.py      # feature engineering (Price_per_SqFt, Infra_Score, etc.)
│   │   └── target_engineering.py  # create Good_Investment & Future_Price_5Y targets
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train_classifier.py    # train Good_Investment model + log to MLflow
│   │   ├── train_regressor.py     # train Future_Price_5Y model + log to MLflow
│   │   ├── evaluation.py          # shared metrics for cls/reg, plots, reports
│   │   ├── registry.py            # optional: load best model from MLflow / artifacts
│   │   └── predict.py             # one entry: predict_investment_and_price(dict)
│   │
│   ├── visualization/
│   │   ├── __init__.py
│   │   ├── eda_plots.py           # city-wise price plots, correlations, trend charts
│   │   └── report.py              # generate EDA HTML / save charts to artifacts/reports
│   │
│   └── pipelines/
│       ├── __init__.py
│       ├── training_pipeline.py   # end-to-end: load → preprocess → features → train → save artifacts
│       └── inference_pipeline.py  # app-facing: load artifacts → run predict()
│
├── app/
│   ├── __init__.py                # create_app() factory (optional)
│   ├── main.py                    # Flask entrypoint (used by gunicorn/Render)
│   ├── forms.py                   # WTForms or simple form model (optional)
│   ├── templates/
│   │   ├── base.html              # common layout
│   │   ├── index.html             # main input form (BHK, size, price, location, etc.)
│   │   ├── results.html           # shows Good/Bad investment + future price + feature importance
│   │   └── explore.html           # visualizations: city heatmaps, trends, etc.
│   └── static/
│       ├── css/
│       │   └── style.css          # styling for dashboard/cards/buttons
│       ├── js/
│       │   └── main.js            # frontend logic, charts init, AJAX (if needed)
│       └── images/
│           └── hero.jpg
│
├── mlflow/
│   └── README.md                  # how to run mlflow ui, experiment names, notes
│
├── mlruns/                        # MLflow tracking directory (auto-created)
│
├── tests/
│   ├── __init__.py
│   ├── test_preprocess.py         # test imputation, duplicate removal, split shapes
│   ├── test_features.py           # test feature/target generation
│   └── test_models.py             # test train/predict, shapes, basic metric thresholds
│
├── .env.example                   # sample env vars (e.g., MLFLOW_TRACKING_URI, FLASK_ENV)
├── .gitignore
├── README.md
├── requirements.txt
├── Procfile                       # web: gunicorn app.main:app
├── runtime.txt                    # python version if needed (Heroku-style; harmless for Render)
├── gunicorn_config.py             # workers, timeout config
└── render.yaml                    # (add this) Render deployment configuration
=======
# Real-Estate-Investment-Advisor
>>>>>>> 2ee70907ec89cd54abe320debf7e1058e76ec889
