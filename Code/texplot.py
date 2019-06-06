#!/usr/bin/env python
## Source: https://github.com/nilsleiffischer/texfig
# texplot.py
import numpy as np
import matplotlib as mpl
from mpl_toolkits.mplot3d.axes3d import Axes3D

mpl.use('pgf')

# return figure size [width,height] for a given scale
def figsize(scale,golden=True,orientation='landscape',columnWidth=False):
    text_width_pt = 510.0                 # Get this from LaTeX
                                                 #using \the\textwidth
    text_height_pt = 672.0                # Get this from LaTeX
                                                 #using \the\textheight

    column_width_pt = 225.8775                   # Get this from LaTeX
                                                 #using \the\textheight

    inches_per_pt = 1.0/72.27                    # Convert pt to inch
    golden_mean = (np.sqrt(5.0)-1.0)/2.0         # Aesthetic ratio (you
                                                 # could change this)

    if columnWidth:
        fig_width = column_width_pt*inches_per_pt*scale # width in inches
    else:
        fig_width = text_width_pt*inches_per_pt*scale # width in inches

    if golden:
        if orientation == 'landscape':
            fig_height = fig_width*golden_mean
        elif orientation == 'portrait':
            fig_height = fig_width/golden_mean
        else:
            print(orientation)
            raise ValueError('Option `orientation` must be either `landscape` (default) or `portrait`')
    else:
        fig_height = text_height_pt*inches_per_pt*scale   # height in inches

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
    "font.size": 10,                    # text size must be specified
                                        # (for spacing)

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
        r"\usepackage{physics}",         # use physics package for symbols
        r"\delimitershortfall=-2pt",
        ]
    }
mpl.rcParams.update(pgf_with_latex)
import matplotlib.pyplot as plt

# Create a new figure
def newfig(width, nrows=1, ncols=1,sharex=False,sharey=True,
        orientation='landscape',columnWidth=False, *args, **kargs):
    plt.clf()
    fig, ax = plt.subplots(nrows,ncols,figsize=figsize(width,
        orientation=orientation,columnWidth=columnWidth),
        sharex=sharex,sharey=sharey,*args,**kargs)
    return fig, ax

# Create a new 3D figure
def new3Dfig(width, nrows=1, ncols=1,sharex=False,sharey=True,
        orientation='landscape',columnWidth=False, *args, **kargs):
    plt.clf()
    fig, ax = plt.subplots(nrows,ncols,figsize=figsize(width,
        orientation=orientation,columnWidth=columnWidth),
        sharex=sharex,sharey=sharey,
        subplot_kw={'projection': '3d'},*args,**kargs)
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
