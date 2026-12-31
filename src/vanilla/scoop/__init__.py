"""vanilla.scoop: the name of vanilla.blocks in vanilla 0.3. The same module, so packages that `import vanilla.scoop as scoop`
(every package published with vanilla 0.3) keep working."""

import sys

import vanilla.blocks as _blocks
from vanilla.blocks import nn as _nn

sys.modules[__name__] = _blocks
sys.modules[__name__ + ".nn"] = _nn
