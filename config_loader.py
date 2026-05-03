import yaml
import os

def load_config(config_path="config.yaml"):
    # Get the directory of the current file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Construct the full path to the config file
    config_file_path = os.path.join(script_dir, config_path)
    
    # Check if the file exists
    if not os.path.exists(config_file_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_file_path}")
    
    # Open and read the YAML file
    with open(config_file_path, 'r') as file:
        config = yaml.safe_load(file)
    
    return config
