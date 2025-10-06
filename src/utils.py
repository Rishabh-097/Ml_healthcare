import json
from pathlib import Path
from typing import Any, Dict

from logger import logger


def ensure_dir(path: str) -> None:
    """
    Ensure a directory exists, creating it if necessary.

    Args:
        path: Directory path to create
    """
    dir_path = Path(path)
    if not dir_path.exists():
        logger.debug(f"Creating directory: {path}")
        dir_path.mkdir(parents=True, exist_ok=True)


def save_json(data: Dict[str, Any], path: str) -> None:
    """
    Save data to a JSON file.

    Args:
        data: Dictionary to save
        path: Output file path
    """
    try:
        logger.debug(f"Saving JSON data to {path}")
        ensure_dir(str(Path(path).parent))
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.debug("JSON data saved successfully")
    except Exception as e:
        logger.error(f"Error saving JSON data to {path}: {str(e)}")
        raise


def load_json(path: str) -> Dict[str, Any]:
    """
    Load data from a JSON file.

    Args:
        path: Input file path

    Returns:
        Dictionary containing loaded data
    """
    try:
        logger.debug(f"Loading JSON data from {path}")
        with open(path, 'r') as f:
            data = json.load(f)
        logger.debug("JSON data loaded successfully")
        return data
    except Exception as e:
        logger.error(f"Error loading JSON data from {path}: {str(e)}")
        raise
