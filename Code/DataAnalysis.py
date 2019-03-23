#!/usr/bin/env python3
# DataAnalysis.py
import scipy as sp
import numpy as np
from scipy.fftpack import diff as psdiff
from scipy.integrate import trapz, solve_ivp
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import texplot

### Debug options
plot_double_soliton = False
plot_decay = False
plot_snapshots = False
plot_entropy = False
plot_int_entropy = False

### Set runtime options
plt.rc('text', usetex=True)
plt.rcParams['text.latex.preamble'] = ['\\usepackage{siunitx}',
        '\\usepackage{physics}']

### Set global parameters
## Physical parameters

# sqrt(C/B) = width
# A/B*sqrt(C/B) width/speed=travel time
# A/G*C/B = decay time
# G/sqrt(B*C) = travel time/decay time

A=14
B=-17
C=-1.3
G=84
F=-0.1

## Relevant timescales
decay_time = abs(A/G*C/B)
travel_time = abs(A/B)*sp.sqrt(abs(C/B))
char_time = min(decay_time,travel_time)

## Code parameters
xMax = 30.*sp.sqrt(abs(C)/abs(B)) # Length of space domain
xNum = 4*128 # Number of space points
tMax = 14*char_time # Length of time domain
tNum = 501 # Number of time points

## Plotting parameters
snapshot_ts = sp.array([0,3,6,9,12])*char_time # Times to plot snapshots
entropy_ts = sp.array([0,3,6,9,12])*char_time # Times to plot entropy

# Mathcal_B values
mathcal_B_d = 2 # spatial dimension
mathcal_B_n0_array = sp.array([0.5,1,1.5,2]) # densities $n_0$ to print
mathcal_B_A = sp.linspace(0,2,100) # Range of electrostatic $A$ to print

# Convert plotting times to indices
snapshot_ts_indxs = sp.floor(sp.array(snapshot_ts)*tNum/tMax).astype(int)
entropy_ts_indxs = sp.floor(sp.array(snapshot_ts)*tNum/tMax).astype(int)

# Make parameters cleaner
snapshot_ts = sp.around(snapshot_ts,2)
entropy_ts = sp.around(entropy_ts,2)

## Define independent variables
dx = xMax / (xNum - 1.0)
x = np.linspace(-0.5*xMax, (0.5-1.0/xNum)*xMax, xNum)
t = np.linspace(0, tMax, tNum)

# Define functions
def kdv(u, t, xMax):
    """Differential equations for the KdV equation, discretized in x."""
    # Compute the x derivatives using the pseudo-spectral method.
    ux = psdiff(u, period=xMax)
    uxx = psdiff(u, period=xMax, order=2)
    uxxx = psdiff(u, period=xMax, order=3)

    # Compute du/dt
    dudt = -u*ux*B/A -uxxx*C/A -ux*F/A + uxx*G/A

    return dudt

def kdv_solution(u0, t, xMax):
    """Use odeint to solve the KdV equation on a periodic domain.

    `u0` is initial condition, `t` is the array of time values at which
    the solution is to be computed, and `xMax` is the length of the
    periodic domain."""

    sol = sp.integrate.solve_ivp(lambda t,y: kdv(y,t,xMax), (0,tMax),
            u0, t_eval=t, method='Radau')['y']
    return sol


# Set the initial conditions.
# Not exact for two solitons on a periodic domain, but close enough...
u0 = 1/sp.cosh(sp.sqrt(abs(B)/abs(C)/12)*x)**2*sp.sign(B*C)

print("Computing the solution.")
sol = kdv_solution(u0, t, xMax)

print("Computing the entropy.")
entropy = sp.gradient(sol,dx,axis=0)**2

int_entropy = sp.integrate.trapz(entropy,dx=dx,axis=0)

print("Plotting.")

if(plot_double_soliton):
    # Temporarily remove dissipation
    G_temp = G
    G = 0

    # Generate soliton with half the required width/height
    u0_double = 1/sp.cosh(sp.sqrt(B/C/12)*(x-0.3*xMax))**2*3

    sol_double = kdv_solution(u0_double, t, xMax)

    # Generate mesh
    T,X = np.meshgrid(t,x)

    # Initialize figure
    fig, ax = texplot.newfig(0.9)

    cax = ax.imshow(sol_double[::-1, :], extent=[0,tMax,-xMax/2,xMax/2])
    clb = fig.colorbar(cax)
    clb.set_label('Charge Density $n$')

    ax.set_xlabel('Time $t$')
    ax.set_ylabel('Distance $x$')
    plt.axis('normal')
    ax.set_title('Fission of Soliton')

    texplot.savefig(fig,'../Figures/Double')

    # Restore dissipation
    G = G_temp

if(plot_decay):

    # Generate mesh
    T,X = np.meshgrid(t,x)

    # Initialize figure
    fig, ax = texplot.new3Dfig(0.9)

    ax.plot_surface(T,X,sol,rstride=5,cstride=30)
    ax.set_xlabel('Time $t$')
    ax.set_ylabel('Distance $x$')
    ax.set_zlabel('Charge Density $n$')
    ax.set_title('Decay of KdV-Burgers Soliton')

    ax.ticklabel_format(axis='x',style='sci',scilimits=(-2,-2))

    # Zoom out slightly so labels aren't cut off
    ax.dist = 11

    texplot.savefig(fig,'../Figures/Decay')


if(plot_snapshots):
    # Initialize figure
    fig, ax = texplot.newfig(0.9)

    ax.plot(x,sol[:,snapshot_ts_indxs])
    ax.annotate('$u_0$', xy=(0.1,0.8), xycoords="axes fraction")
    ax.annotate('', xy=(0.2,0.7), xytext=(0.02,0.7),
            xycoords="axes fraction", arrowprops={'arrowstyle': '<-'})

    ax.set_xlabel('Distance $x$')
    ax.set_ylabel('Charge Density $n$')
    ax.set_title('Density Profile at Successive Times')

    ax.legend(snapshot_ts, title='Time $t$')

    texplot.savefig(fig,'../Figures/Snapshots')

if(plot_entropy):

    # Initialize figure
    fig, ax = texplot.newfig(0.9, 2,sharex=True,sharey=False)

    ax[0].plot(x,entropy[:,entropy_ts_indxs])
    ax[1].plot(x,sol[:,entropy_ts_indxs])

    ax[1].set_xlabel('Distance $x$')
    ax[0].set_ylabel('Entropy\nProduction $\partial_{\\mu} s^{\\mu}$')
    ax[1].set_ylabel('Charge\nDensity $n$')
    ax[0].set_title('Entropy Production and Charge Density')

    ax[0].legend(entropy_ts, title='Time $t$')

    ax[0].annotate('a)', xy=(0.02,0.8), xycoords="axes fraction")

    ax[1].annotate('b)', xy=(0.02,0.8), xycoords="axes fraction")
    ax[1].annotate('$u_0$', xy=(0.1,0.6), xycoords="axes fraction")
    ax[1].annotate('', xy=(0.2,0.5), xytext=(0.02,0.5),
            xycoords="axes fraction", arrowprops={'arrowstyle': '->'})

    fig.tight_layout()

    texplot.savefig(fig,'../Figures/Entropy')


if(plot_int_entropy):

    # Initialize figure
    fig, ax = texplot.newfig(0.9)

    ax.plot(t,int_entropy)
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

    ax.set_xlabel('Time $t$')
    ax.set_ylabel('Entropy Production $\\int \\partial_{\\mu} s^{\\mu} \\dd{x}$')
    ax.set_title('Total Instantaneous Entropy Production')

    texplot.savefig(fig,'../Figures/Int-Entropy')
