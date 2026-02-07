"""Configuration for testing environment."""

import os
from pathlib import Path

# Set testing environment
os.environ["ENVIRONMENT"] = "testing"
os.environ["BATCH_SIZE"] = "1"

# Test paths
TEST_DIR = Path(__file__).parent
PROJECT_DIR = TEST_DIR.parent
