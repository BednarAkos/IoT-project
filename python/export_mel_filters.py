# Writes the mel filters of features.py as a .h file.
# Each triangle is non-zero only on a few FFT bins, so for each band we store the first bin, the number of bins and their weights (about 1 KB).
import numpy as np
from features import FILTERS, N_BINS, N_MEL

OUTS = ["firmware/feature_test/mel_filters.h", "firmware/device_training/mel_filters.h"]

starts, lengths, weights = [], [], []
for m in range(N_MEL):
    nonzero = np.nonzero(FILTERS[m])[0]
    first, last = nonzero[0], nonzero[-1]
    starts.append(first)
    lengths.append(last - first + 1)
    weights.extend(FILTERS[m, first : last + 1])

# Each Arduino sketch needs its own copy (the IDE compiles files in the sketch folder)
for out in OUTS:
    with open(out, "w") as f:
        f.write("// Made by python/export_mel_filters.py, do not edit by hand.\n")
        f.write(
            f"// {N_MEL} mel bands over {N_BINS} FFT bins. Band m uses bins MEL_START[m] to\n"
        )
        f.write(
            "// MEL_START[m] + MEL_LENGTH[m] - 1, with weights from MEL_WEIGHTS.\n\n"
        )
        f.write("#ifndef MEL_FILTERS_H\n#define MEL_FILTERS_H\n\n")
        f.write(f"const int MEL_START[{N_MEL}] = {{{', '.join(map(str, starts))}}};\n")
        f.write(
            f"const int MEL_LENGTH[{N_MEL}] = {{{', '.join(map(str, lengths))}}};\n"
        )
        f.write(f"const float MEL_WEIGHTS[{len(weights)}] = {{\n")
        for i in range(0, len(weights), 8):
            f.write("  " + ", ".join(f"{w:.8f}f" for w in weights[i : i + 8]) + ",\n")
        f.write("};\n\n#endif\n")
    print("wrote", out, "with", len(weights), "weights")
