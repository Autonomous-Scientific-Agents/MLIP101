"""Upload hf_release/ to the Hugging Face Hub. Usage: python jobs/push_hf.py REPO_ID [--public]"""
import argparse
from huggingface_hub import HfApi
ap = argparse.ArgumentParser(); ap.add_argument("repo"); ap.add_argument("--public", action="store_true")
a = ap.parse_args()
api = HfApi()
api.create_repo(a.repo, repo_type="model", private=not a.public, exist_ok=True)
info = api.upload_folder(repo_id=a.repo, folder_path="hf_release", commit_message="All model versions r0-r3, code, benchmarks")
print(info)
