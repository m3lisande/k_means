import argparse
import os
import sys
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


# Cmd line parsing-------------------------------------------------------------
def cmdLineParsing():
    parser = argparse.ArgumentParser()
    parser.add_argument("datafile", help="input data file")
    parser.add_argument(
        "--labels",
        default=None,
        help="optional explicit path to labels file (default: Labels_<basename>)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="optional output PNG path (default: Clustering_<basename>.png)",
    )

    args = parser.parse_args()

    if not os.path.isfile(args.datafile):
        sys.exit(f"Error: input data file '{args.datafile}' is unreachable!")

    return args


# Main code-------------------------------------------------------------------
args = cmdLineParsing()
fname = args.datafile
basename = os.path.basename(fname)

labels_path = args.labels if args.labels else f"Labels_{basename}"
if not os.path.isfile(labels_path):
    sys.exit(f"Error: labels file '{labels_path}' is unreachable!")

out_png = args.output if args.output else f"Clustering_{basename}.png"

# read data instances---------------------------------------------------------
with open(fname, "r", encoding="utf-8") as fo:
    lines_instances = fo.readlines()

# read labels-----------------------------------------------------------------
with open(labels_path, "r", encoding="utf-8") as fo:
    lines_labels = fo.readlines()

# initialize three arrays dedicated to store the coordinates and the cluster label of each data instance
x = []
y = []
label = []

for line in lines_instances:
    p = line.split()
    if not p:
        continue
    x.append(float(p[0]))
    y.append(float(p[1]))

for line in lines_labels:
    p = line.split()
    if not p:
        continue
    label.append(int(p[0]))

if len(x) != len(label):
    print(
        f"Warning: {len(x)} points in '{fname}' vs {len(label)} labels in '{labels_path}'; plotting min count."
    )

# plot the points in different colors and markers according to their labels
colors = [
    "green", "blue", "red", "orange", "cyan", "brown", "pink", "purple", "olive", "gray",
    "darkred", "darkgreen", "darkorange", "darkblue", "violet", "darkcyan", "maroon", "deeppink", "olivedrab", "darkgray",
    "tomato", "lime", "cornflowerblue", "bisque", "magenta", "darkturquoise", "sandybrown", "hotpink", "darkkhaki", "silver",
    "lightcoral", "lightgreen", "dodgerblue", "wheat", "orchid", "lightseagreen", "darksalmon", "palevioletred", "gold", "dimgray",
]
markers = [
    "s", "v", "o", "^", "<", ">", "p", "P", "*", "X",
    "D", "1", "d", "2", "+", "3", "|", "4", "x", "_",
    "X", "*", "P", "p", ">", "o", "s", "v", "^", "<",
    "_", "3", "|", "x", "+", "4", "D", "2", "d", "1",
]

n_plot = min(len(x), len(label))
for i in range(n_plot):
    lbl = label[i]
    plt.scatter(
        x[i],
        y[i],
        c=colors[lbl % len(colors)],
        marker=markers[lbl % len(markers)],
        s=10,
    )

plt.savefig(out_png, dpi=400)
