import os
import requests
from dotenv import load_dotenv

load_dotenv()

username = os.environ.get("DAGSHUB_USERNAME")
repo = os.environ.get("DAGSHUB_REPO")
token = os.environ.get("DAGSHUB_TOKEN")

print("username:", repr(username))
print("repo:", repr(repo))
print("token (first 6 chars):", repr(token[:6]) if token else None, "len:", len(token) if token else 0)

url = f"https://dagshub.com/{username}/{repo}.mlflow/api/2.0/mlflow/experiments/list"
resp = requests.get(url, auth=(username, token))
print(resp.status_code)
print(resp.text[:300])