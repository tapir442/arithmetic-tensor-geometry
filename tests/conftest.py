# Copyright (c) 2027 Martin Mayerhofer-Schöpf
# SPDX-License-Identifier: MIT
# Released under the MIT License; full text in the file LICENSE-CODE.

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent / 'code'
sys.path.insert(0, str(CODE))
