import argparse
from src.training.train import main as train_dl
from src.models.baseline_svm import run_baseline
import yaml

def main():
    parser = argparse.ArgumentParser(description="Speech Emotion Recognition Project")
    parser.add_argument("--mode", type=str, default="dl", choices=["dl", "baseline"], help="Training mode")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file")
    
    args = parser.parse_args()
    
    if args.mode == "dl":
        print("Starting Deep Learning Pipeline...")
        train_dl(args.config)
    else:
        print("Starting Baseline Pipeline...")
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        run_baseline(config['data']['raw_dir'])

if __name__ == "__main__":
    main()
