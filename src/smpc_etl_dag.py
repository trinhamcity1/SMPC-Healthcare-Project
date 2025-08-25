from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {"owner": "airflow", "depends_on_past": False, "retries": 0}

with DAG(
    dag_id="smpc_healthcare_etl",
    default_args=default_args,
    start_date=datetime(2025, 8, 1),
    schedule_interval="@daily",
    catchup=False,
) as dag:

    make_data = BashOperator(
        task_id="make_synthetic",
        bash_command="python /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/src/make_synthetic.py --out /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/data/all_patients.csv"
    )

    split_sites = BashOperator(
        task_id="split_sites",
        bash_command="python /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/src/split_sites.py --inp /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/data/all_patients.csv --outdir /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/data/sites"
    )

    train = BashOperator(
        task_id="train_baseline",
        bash_command="python /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/src/train_baseline.py --sites_dir /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/data/sites --model /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/outputs/model.joblib --preds /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/outputs/predictions.csv"
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command="python /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/src/eval.py --preds /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/outputs/predictions.csv --metrics /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/outputs/metrics.json"
    )

    calendar = BashOperator(
        task_id="calendar_aggregates",
        bash_command="python /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/src/calendar_aggregates.py --preds /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/outputs/predictions.csv --outdir /Users/trinham/Documents/SMPC-Healthcare-Project-Tri-Nham/outputs"
    )

    make_data >> split_sites >> train >> evaluate >> calendar
