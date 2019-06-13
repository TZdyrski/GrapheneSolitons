#!/usr/bin/env python
## Source: https://github.com/nilsleiffischer/texfig
# texplot.py
import numpy as np
import matplotlib as mpl

# Patch xpdf_distill to fix incorrect parameter
def new_xpdf_distill(tmpfile, eps=False, ptype='letter', bbox=None, rotated=False):
    import glob
    import os
    import shutil
    import logging
    _log = logging.getLogger(__name__)

    # For some reason, mplcairo passes False to eps parameter, even when
    # is_eps = True; since I know I am only using eps files, set
    # eps=True
    eps = True
    """
    Use ghostscript's ps2pdf and xpdf's/poppler's pdftops to distill a file.
    This yields smaller files without illegal encapsulated postscript
    operators. This distiller is preferred, generating high-level postscript
    output that treats text as text.
    """
    pdffile = tmpfile + '.pdf'
    psfile = tmpfile + '.ps'

    # Pass options as `-foo#bar` instead of `-foo=bar` to keep Windows happy
    # (https://www.ghostscript.com/doc/9.22/Use.htm#MS_Windows).
    mpl.cbook._check_and_log_subprocess(
        ["ps2pdf",
         "-dAutoFilterColorImages#false",
         "-dAutoFilterGrayImages#false",
         "-dAutoRotatePages#/None", # This is the patch
         "-sGrayImageFilter#FlateEncode",
         "-sColorImageFilter#FlateEncode",
         "-dEPSCrop" if eps else "-sPAPERSIZE#%s" % ptype,
         tmpfile, pdffile], _log)
    mpl.cbook._check_and_log_subprocess(
        ["pdftops", "-paper", "match", "-level2", pdffile, psfile], _log)

    os.remove(tmpfile)
    shutil.move(psfile, tmpfile)

    if eps:
        mpl.backends.backend_ps.pstoeps(tmpfile)

    for fname in glob.glob(tmpfile+'.*'):
        os.remove(fname)

from mpl_toolkits.mplot3d.axes3d import Axes3D

# Use mplcairo backend to correct eps text alignment and font
# specification
# Must be installed from (https://github.com/matplotlib/mplcairo)
mpl.use("module://mplcairo.base")

# Patch xpdf_distill to fix incorrect parameter
mpl.backends.backend_ps.xpdf_distill = new_xpdf_distill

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
    "text.usetex": True,                # use LaTeX to write all text
    "font.family": "serif",
    "font.serif": 'cmr10',              # blank entries should cause
                                        # plots to inherit fonts from
                                        # the document
    "font.sans-serif": [],
    "font.size": 10,                    # text size must be specified
                                        # (for spacing)
    "ps.usedistiller": 'xpdf',          # Don't rasterize text
    "font.monospace": [],
    "figure.figsize": figsize(0.9),     # default fig size of 0.9
                                        # textwidth
    "legend.framealpha": 1.0,           # remove transparency so ps/eps
                                        # doesn't rasterize
    "text.latex.preamble": [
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
def newfig(width,nrows=1,ncols=1,pad=0.1,sharex=False,sharey=True,
        orientation='landscape',columnWidth=False, *args, **kargs):
    plt.clf()
    fig, ax = plt.subplots(nrows,ncols,figsize=figsize(width,
        orientation=orientation,columnWidth=columnWidth),
        sharex=sharex,sharey=sharey,*args,**kargs)
    # Set padding
    fig.set_tight_layout({'pad':pad})
    return fig, ax

# Create a new 3D figure
def new3Dfig(width,nrows=1,ncols=1,pad=0.1,sharex=False,sharey=True,
        orientation='landscape',columnWidth=False, *args, **kargs):
    plt.clf()
    fig, ax = plt.subplots(nrows,ncols,figsize=figsize(width,
        orientation=orientation,columnWidth=columnWidth),
        sharex=sharex,sharey=sharey,
        subplot_kw={'projection': '3d'},*args,**kargs)
    # Set padding
    fig.set_tight_layout({'pad':pad})
    return fig, ax

# Save a pdf and pgf version of the figure
def savefig(fig,filename,*args,**kargs):
    fig.savefig('{}.eps'.format(filename),facecolor=fig.get_facecolor(),*args,**kargs)
    fig.savefig('{}.pdf'.format(filename),facecolor=fig.get_facecolor(),*args,**kargs)
