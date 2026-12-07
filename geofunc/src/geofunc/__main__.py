# SPDX-License-Identifier: Apache-2.0
"""``python -m geofunc`` = the ``geofunc`` command."""
import sys

from .cli import main

sys.exit(main())
