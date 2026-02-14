import os
import shutil
import pytest
from src.data_generation.synthetic_generator import SyntheticVitalGenerator

@pytest.fixture
def temp_output_dir():
    dir_path = "tests/temp_data"
    os.makedirs(dir_path, exist_ok=True)
    yield dir_path
    shutil.rmtree(dir_path)

def test_synthetic_generator_initialization(temp_output_dir):
    generator = SyntheticVitalGenerator(
        output_dir=temp_output_dir,
        seed=42
    )
    # n_patients is not an attribute of generator, it is derived from config
    assert generator.sampling_rate == 1.0

def test_generate_patient_data(temp_output_dir):
    generator = SyntheticVitalGenerator(
        output_dir=temp_output_dir,
        seed=42
    )
    # Set VERY short duration for test speed
    generator.duration = 5  # 5 seconds
    
    # Generate data
    generator.generate_all()
    
    # Check combined file
    expected_file = os.path.join(temp_output_dir, "all_patients.csv")
    assert os.path.exists(expected_file)
    
    import pandas as pd
    df = pd.read_csv(expected_file)
    assert len(df) > 0
    assert "hr" in df.columns
    assert "spo2" in df.columns
    assert "sbp" in df.columns
    
    # Check individual files
    # We expect P001.csv etc.
    assert os.path.exists(os.path.join(temp_output_dir, "P001.csv"))
