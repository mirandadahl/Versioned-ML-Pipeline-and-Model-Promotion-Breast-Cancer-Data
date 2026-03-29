# Versioned ML Pipeline and Model Promotion (Breast Cancer Data)

This repo builds an **end-to-end ML pipeline** using Apache Airflow, trains a model on the **breast cancer** dataset, promotes versioned artifacts to **S3**, and serves predictions with **FastAPI**.


## Project Structure

```
lab4_model_training/
├── dags/
│   └── ml_training_pipeline_v2.py      # Train + Evaluate + Promote model
├── src/
│   ├── ml_pipeline/
│   │   ├── data.py                     # data generation / loading
│   │   └── model.py                    # Breast cancer model path + max_iter
│   └── app/
│       └── api.py                      # /model/info + breast cancer features
├── scripts/
│   ├── generate_data.py                # Generate dataset
│   ├── train_model.py                  # Train model
│   └── serve_api.py                    # Breast cancer model path
├── models/                             # Trained model artifacts (created at runtime)
│   ├── breast_cancer_model.pkl
│   ├── metrics.json
│   └── metadata.json
├── airflow_home/                       # Airflow metadata (creates after set up)
├── setup_airflow.sh
└── README.md
```

## Environment Setup

1. Create and activate:

```
python3 -m venv ~/venvs/airflow-class
source ~/venvs/airflow-class/bin/activate
```

2. Install dependencies:

```
pip install -r requirements.txt
```

The `requirements.txt` pins **Airflow 2.10.2**. If you are not on Python 3.10, update the constraints line to match (`constraints-3.9.txt` or `constraints-3.11.txt`).  


## Airflow Setup

Run the setup script:

```
./setup_airflow.sh
```

This will:  
- Set `AIRFLOW_HOME` inside this project.  
- Initialize the Airflow database.  
- Create an admin user (`admin / MySecurePassword123`).  
- Symlink your `dags/` folder into Airflow’s DAGs directory.  


## Running Airflow

**Important:** Every terminal needs the environment variables set before running any `airflow` command. Without this there can be errors. 

#### Terminal 1 — Webserver

```bash
cd ~/environment/lab4_model_training
source ~/venvs/airflow-class/bin/activate
export AIRFLOW_HOME=/home/ec2-user/environment/lab4_model_training/airflow_home
export AIRFLOW__CORE__DAGS_FOLDER=/home/ec2-user/environment/lab4_model_training/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=False
airflow webserver --port 8080
```

#### Terminal 2 — Scheduler

```bash
cd ~/environment/lab4_model_training
source ~/venvs/airflow-class/bin/activate
export AIRFLOW_HOME=/home/ec2-user/environment/lab4_model_training/airflow_home
export AIRFLOW__CORE__DAGS_FOLDER=/home/ec2-user/environment/lab4_model_training/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=False
airflow scheduler
```

Go to: http://<ipaddress>:8080  
Login: `admin / MySecurePassword123`

Replace `<ipaddress>` with your EC2 instance’s **public IPv4 address**.  

---

## DAGs to Explore

- **ml_training_pipeline_v2** — three-step pipeline:
  1. **train_model** — loads breast cancer dataset, trains Logistic Regression, saves model
  2. **evaluate_model** — computes accuracy, saves `metrics.json` and `metadata.json`
  3. **promote_model** — if accuracy >= 0.94, uploads artifacts to S3; otherwise fails

## S3 Model Storage

When the model passes the quality threshold the promote step uploads to:

```
s3://mlops-2026-spring/models/<model_version>/
    breast_cancer_model.pkl
    metrics.json
    metadata.json
```

## Testing Without Airflow

You can also run scripts directly:

```bash
cd ~/environment/lab4_model_training
source ~/venvs/airflow-class/bin/activate
python scripts/generate_data.py
python scripts/train_model.py
python scripts/serve_api.py
```

---

## Serving the Model with FastAPI

After training the model, you can serve it with FastAPI.

1. Run the API:

#### Terminal 3 - API Server

```bash
cd ~/environment/lab4_model_training
source ~/venvs/airflow-class/bin/activate
python scripts/serve_api.py
```

2. Open docs: http://<ipaddress>:8000/docs  