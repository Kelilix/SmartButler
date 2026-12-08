"""``python -m smartbutler.scripts.golden_qa`` 的入口。

Author: SmartButler Team
Date: 2026-12-06
"""

from __future__ import annotations

import sys

from smartbutler.scripts.golden_qa.runner import main

if __name__ == "__main__":
    sys.exit(main())
