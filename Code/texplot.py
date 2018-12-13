#!/usr/bin/env python
## Source: https://github.com/nilsleiffischer/texfig
# texplot.py
import numpy as np
import matplotlib as mpl
from mpl_toolkits.mplot3d.axes3d import Axes3D

# return figure size [width,height] for a given scale
def figsize(scale):
    fig_width_pt = 469.75502                     # Get this from LaTeX
                                                 #using \the\textwidth
    fig_height_pt = 211.3                        # Get this from LaTeX
                                                 #using \the\textheight
    inches_per_pt = 1.0/72.27                    # Convert pt to inch
    golden_mean = (np.sqrt(5.0)-1.0)/2.0         # Aesthetic ratio (you
                                                 # could change this)
    fig_width = fig_width_pt*inches_per_pt*scale # width in inches
#    fig_height = fig_height_pt*inches_per_pt*scale   # height in inches
    fig_height = fig_width*golden_mean           # height in inches
    fig_size = [fig_width,fig_height]
    return fig_size

# set matplotlibrc params
pgf_with_latex = {                      # setup matplotlib to use latex
                                        # for output
    "pgf.texsystem": "pdflatex",        # change this if using xetex or
                                        # lautex
    "text.usetex": True,                # use LaTeX to write all text
    "pgf.rcfonts": False,               # Disable automatic choosing of
                                        # fonts
    "font.family": "serif",
    "font.serif": [],                   # blank entries should cause
                                        # plots to inherit fonts from
                                        # the document
    "font.sans-serif": [],
    "font.monospace": [],
    "figure.figsize": figsize(0.9),     # default fig size of 0.9
                                        # textwidth
    "figure.autolayout": True,          # allow matplotlib to re-arrange
                                        # objects
    "pgf.preamble": [
        r"\usepackage[utf8x]{inputenc}", # use utf8 fonts
        r"\usepackage[T1]{fontenc}",     # plots will be generated using
                                         # this preamble
        r"\usepackage{siunitx}",         # typsetting units
        r'\sisetup{detect-all}',         # force siunitx to actually use
                                         # your fonts
        r"\usepackage{physics}",          # use physics package for symbols
        ]
    }
mpl.rcParams.update(pgf_with_latex)
import matplotlib.pyplot as plt

# Create a new figure
def newfig(width, nrows=1, ncols=1,sharex=False,sharey=True,
        *args, **kargs):
    plt.clf()
    fig, ax = plt.subplots(nrows,ncols,figsize=figsize(width),
            sharex=sharex,sharey=sharey,*args,**kargs)
    return fig, ax

# Create a new 3D figure
def new3Dfig(width, nrows=1, ncols=1,sharex=False,sharey=True):
    plt.clf()
    fig, ax = plt.subplots(nrows,ncols,figsize=figsize(width),
            sharex=sharex,sharey=sharey,subplot_kw={'projection': '3d'})
    return fig, ax

# Save a pdf and pgf version of the figure
def savefig(fig,filename,tight=True,*args,**kargs):
    if tight:
        bbox_inches = 'tight'
        pad_inches = 0
    else:
        bbox_inches = None
        pad_inches = None
    fig.savefig('{}.pgf'.format(filename),bbox_inches=bbox_inches,pad_inches=pad_inches,facecolor=fig.get_facecolor(),*args,**kargs)
    fig.savefig('{}.pdf'.format(filename),bbox_inches=bbox_inches,pad_inches=pad_inches,facecolor=fig.get_facecolor(),*args,**kargs)
