"""
LaSCal: label-shift calibration without target labels.

Code by the authors of
    T. Popordanoska, G. Radevski, T. Tuytelaars, M. B. Blaschko.
    LaSCal: Label-Shift Calibration without Target Labels. NeurIPS 2024.
taken (with minor adaptations) from https://github.com/tpopordanoska/label-shift-calibration.
All credit for this code goes to its authors; it is not covered by the license of this repository.
"""
from .calibration_error import *
from .importance_weights import *
from .post_hoc_calibration import *

'''
This module imports the LasCal project
git+https://github.com/tpopordanoska/label-shift-calibration.git@2360080

'''