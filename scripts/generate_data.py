"""
Data Generation Script — Generate synthetic patient vital sign datasets.

Usage:
    python scripts/generate_data.py [--n_patients 10] [--output data/]
"""

import sys
import os
import argparse
import yaml

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_generation.synthetic_generator import SyntheticVitalGenerator


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic vital sign data")
    parser.add_argument("--n_patients", type=int, default=10,
                        help="Number of patients to generate")
    parser.add_argument("--output", type=str, default="data/raw",
                        help="Output directory")
    parser.add_argument("--duration_minutes", type=int, default=30,
                        help="Duration per patient in minutes")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--config", type=str, default="config/default.yaml",
                        help="Path to config file")
    args = parser.parse_args()

    print(f"Generating synthetic data for {args.n_patients} patients...")
    print(f"Duration: {args.duration_minutes} minutes per patient")
    print(f"Output: {args.output}")
    print(f"Seed: {args.seed}")
    
    # Ensure output directory exists
    os.makedirs(args.output, exist_ok=True)

    generator = SyntheticVitalGenerator(
        config_path=args.config,
        clinical_ranges_path="config/clinical_ranges.yaml",
        output_dir=args.output,
        seed=args.seed,
    )
    
    # Override defaults with CLI args if necessary (though generator uses config/defaults)
    # The generator's generate_all method generates based on its internal state.
    # To respect CLI args, we should update the generator instance attributes.
    generator.n_patients = args.n_patients
    generator.duration_sec = args.duration_minutes * 60

    generator.generate_all()
    print(f"\nDone! Data saved to {args.output}/")


if __name__ == "__main__":
    main()
