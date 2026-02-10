
# competition_lib.py - Facade for backward compatibility
# This file re-exports everything from the new competition_src package.

import sys
import os
import time
import gc
import warnings
import argparse
import tracemalloc
import psutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm.auto import tqdm

# Import everything from the new package
from competition_src import *
# Explicitly re-export standard lib modules if they were relied upon (safe bet)
import competition_src.config as config
import competition_src.utils as utils
import competition_src.metrics as metrics
import competition_src.features as features
import competition_src.validation as validation
import competition_src.models as models
import competition_src.pipeline as pipeline

# Ensure all original global names are available
# (The star import from competition_src should cover most, but we double check)

# If driver.ipynb used 'lib.LITE_MODELS', it's in config, exposed by __init__
# If driver.ipynb used 'lib.run_pipeline', it's in pipeline, exposed by __init__
