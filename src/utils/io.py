import json
import yaml
from pathlib import Path

def load_yaml(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)
        
def save_json(data, path):
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)
