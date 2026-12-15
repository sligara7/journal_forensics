"""Check the R reimplementation against values printed by R itself."""
import numpy as np

import seedlib

for (name, seed), want in {**seedlib.R_REFERENCE, **seedlib.MATLAB_REFERENCE}.items():
    if name not in seedlib.STREAMS:
        print(f"skip {name}: not available (see matlab_randn_loader.py)")
        continue
    got = seedlib.stream(name, seed, len(want))
    places = 4 if name == "MATLAB.randn" else 7
    assert np.allclose(np.round(got, places), want, atol=0.6 * 10 ** -places), (name, seed, got, want)
    print(f"ok  {name} seed={seed}: {np.round(got, 7).tolist()}")
