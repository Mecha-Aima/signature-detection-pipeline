import os
import requests
from dotenv import load_dotenv

load_dotenv()

repo = os.environ.get("DAGSHUB_REPO")
username = os.environ.get("DAGSHUB_USERNAME")
token = os.environ.get("DAGSHUB_TOKEN")

url = f"https://dagshub.com/{username}/{repo}.mlflow/api/2.0/mlflow/experiments/list"

print("--- Attempt 1: username + token ---")
resp = requests.get(url, auth=(username, token))
print(resp.status_code, resp.text[:150])

print("--- Attempt 2: token + token ---")
resp2 = requests.get(url, auth=(token, token))
print(resp2.status_code, resp2.text[:150])