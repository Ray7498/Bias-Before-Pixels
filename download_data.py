import argparse
from huggingface_hub import snapshot_download
from src.paths import MODELS_DIR

DATASET_REPO = "rayyan-ahmed/ads-ground-truth"  # Hugging Face dataset with the ground-truth files


def main():
    parser = argparse.ArgumentParser(description="Download the ground-truth files from Hugging Face into MODELS/.")
    parser.add_argument("--repo_id", type=str, default=DATASET_REPO, help="Hugging Face dataset id.")
    parser.add_argument("--local_dir", type=str, default=str(MODELS_DIR), help="Where to put the files (default: MODELS/ in the repo root).")
    args = parser.parse_args()
    snapshot_download(repo_id=args.repo_id, repo_type="dataset", local_dir=args.local_dir,
                      allow_patterns=["*/GROUND_TRUTH_DISTRIBUTIONS_*/COMBINED/*.csv"])
    print(f"Downloaded the ground-truth files to {args.local_dir}")


if __name__ == "__main__":
    main()
