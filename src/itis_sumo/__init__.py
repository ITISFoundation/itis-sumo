"""itis-sumo: headless core of the MetaModeling tools.

Computational core of the Dakota-based MetaModeling modules
as a standalone, importable, headless package.
"""

from itis_sumo.core.dakota_object import DakotaObject, working_directory
from itis_sumo.core.wiofiles import capture_to_file

__all__ = ["DakotaObject", "capture_to_file", "working_directory"]
