import os
from pathlib import Path

def ensure_directory_exists(dir_path: str):
    """Ensures that the directory exists, creating it if necessary."""
    Path(dir_path).mkdir(parents=True, exist_ok=True)

def get_env_variable(var_name: str, default: str = None) -> str:
    """Safely fetch an environment variable."""
    return os.environ.get(var_name, default)

def get_project_root() -> Path:
    """Returns the project root directory as a Path object."""
    return Path(__file__).parent.parent
