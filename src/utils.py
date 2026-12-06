
"""
Module: utils.py

Purpose:
Contains reusable utility functions for the
Preventive Maintenance Prediction System.
"""

import logging
import pickle
import json

from pathlib import Path


def setup_logging(log_dir):
    """
    Configure application logging.

    Args:
        log_dir (Path): Directory for log files.
    """

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_dir / "project.log"),
            logging.StreamHandler()
        ]
    )


def create_directories(directories):
    """
    Create multiple directories if they do not exist.

    Args:
        directories (list): List of directory paths.
    """

    for directory in directories:
        Path(directory).mkdir(
            parents=True,
            exist_ok=True
        )


def save_object(file_path, obj):
    """
    Save a Python object using pickle.

    Args:
        file_path (Path): Destination file path.
        obj: Python object to save.
    """

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "wb") as file:
        pickle.dump(obj, file)


def load_object(file_path):
    """
    Load a serialized Python object.

    Args:
        file_path (Path): Saved object location.

    Returns:
        object: Loaded Python object.
    """

    with open(file_path, "rb") as file:
        return pickle.load(file)


def save_json(file_path, data):
    """
    Save evaluation metrics or configuration data as JSON.

    Args:
        file_path (Path): Destination JSON path.
        data (dict): Dictionary containing results.
    """

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w") as file:
        json.dump(data, file, indent=4)
