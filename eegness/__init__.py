"""eegness: eta, an ABX measure of how much EEG meaning a frozen EEG representation carries.
"""
__version__ = "0.1.0"

import os as _os
from pathlib import Path as _Path

# Where the raw data and cached banks live (default ~/eeg_data; override with EEGNESS_DATA).
DATA = _Path(_os.environ.get("EEGNESS_DATA", _Path.home() / "eeg_data")).expanduser()
