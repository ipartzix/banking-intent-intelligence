# scripts/deploy_space.py

from huggingface_hub import HfApi

api = HfApi()
space = "ipartzix/banking-intent-demo"
api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(
    folder_path="app",
    repo_id=space,
    repo_type="space",
    ignore_patterns=["__pycache__/*", "*.pyc"],
)
print("https://huggingface.co/spaces/" + space)