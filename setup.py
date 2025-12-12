from setuptools import find_packages, setup

setup(
    name='real_estate_investment_advisor',
    version='0.1.0',
    author='Saurabh Kumar',
    author_email='ssaurabhkumar061@gmail.com',
    description='Machine Learning system for real estate investment recommendation and future price prediction',
    packages=find_packages(),
    install_requires=[
        "pandas",
        "numpy",
        "scikit-learn",
        "xgboost",
        "mlflow",
        "flask",
        "gunicorn",
        "matplotlib",
        "seaborn",
        "joblib",
        "python-dotenv",
    ],
)
