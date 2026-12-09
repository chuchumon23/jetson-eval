import os
from pathlib import Path
import sys

# Nuvo uses the image's freshly compiled CUDA extensions. Without PCDET_ROOT,
# preserve the normal checkout-based workflow (independent of current cwd).
root = os.environ.get('PCDET_ROOT', str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, root)
