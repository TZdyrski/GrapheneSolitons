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
plot_mathcal_B = False

### Set runtime options
plt.rc('text', usetex=True)
plt.rcParams['text.latex.preamble'] = ['\\usepackage{siunitx}',
        '\\usepackage{physics}']

### Set global parameters
## Physical parameters

# G/sqrt(B*C) = decay/width
# sqrt(C/B) = width
# A/B*sqrt(C/B) time/width

# A/G*C/B = decay time

A=-7.1
B=6.1
C=1.2
G=-3.9

## Code parameters
xMax = 30.*sp.sqrt(abs(C)/abs(B)) # Length of space domain
xNum = 128 # Number of space points
tMax = 14*abs(A)/abs(B)*sp.sqrt(abs(C)/abs(B)) # Length of time domain
tNum = 1001 # Number of time points

## Plotting parameters
snapshot_ts = (sp.array([0,3,6,9,12])*abs(A)/abs(B)*sp.sqrt(abs(C)/abs(B))).astype(int) # Times to plot snapshots
entropy_ts = (sp.array([0,3,6,9,12])*abs(A)/abs(B)*sp.sqrt(abs(C)/abs(B))).astype(int) # Times to plot entropy

# Mathcal_B values
mathcal_B_d = 2 # spatial dimension
mathcal_B_n0_array = sp.array([0.5,1,1.5,2]) # densities $n_0$ to print
mathcal_B_A = sp.linspace(0,2,100) # Range of electrostatic $A$ to print

# Convert plotting times to indices
snapshot_ts_indxs = sp.floor(sp.array(snapshot_ts)*tNum/tMax).astype(int)
entropy_ts_indxs = sp.floor(sp.array(snapshot_ts)*tNum/tMax).astype(int)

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
    dudt = -u*ux*B/A -uxxx*C/A + uxx*G/A

    return dudt

def kdv_solution(u0, t, xMax):
    """Use odeint to solve the KdV equation on a periodic domain.

    `u0` is initial condition, `t` is the array of time values at which
    the solution is to be computed, and `xMax` is the length of the
    periodic domain."""

    sol = sp.integrate.solve_ivp(lambda t,y: kdv(y,t,xMax), (0,tMax),
            u0, t_eval=t)['y']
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

    ax.plot_surface(T,X,sol)
    ax.set_xlabel('Time $t$')
    ax.set_ylabel('Distance $x$')
    ax.set_title('Decay of KdV-Burgers Soliton')

    texplot.savefig(fig,'../Figures/Decay')


if(plot_snapshots):
    # Initialize figure
    fig, ax = texplot.newfig(0.9)

    ax.plot(x,sol[:,snapshot_ts_indxs])
    ax.annotate('$u_0$', xy=(0.1,0.8), xycoords="axes fraction")
    ax.annotate('', xy=(0.2,0.7), xytext=(0.02,0.7),
            xycoords="axes fraction", arrowprops={'arrowstyle': '<-'})

    ax.set_xlabel('Distance $x$')
    ax.set_ylabel('$Charge Density n$')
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

if(plot_mathcal_B):

    # Make names shorter for writing formulas
    d = mathcal_B_d
    A = mathcal_B_A
    n0_array = mathcal_B_n0_array
    n0 = 1
    u0 = sp.linspace(-0.95,0.95,100) # Range of electrostatic $A$ to print
    A_array = sp.array([0,0.4,0.8,1.2,1.6])

    mathcal_B = sp.zeros((u0.size,A_array.size))
    for i in range(0,A_array.size):
        A = A_array[i]
        P0= 2*sp.pi/3/sp.sqrt(4*sp.pi)*sp.absolute(n0)**((d+1)/d)
        v0=u0*(d-1)/(u0**2-d)+sp.sqrt(d)/(u0**2-d)*sp.sqrt(1+A*d*n0**2/P0/(d+1)*(d-u0**2)/(1-u0**2))

        mathcal_B[:,i] = 3*d*(u0+v0)**2-(1+u0*v0)**2

    # Initialize figure
    fig, ax = texplot.newfig(1.0,columnWidth=True,orientation='portrait')

    ax.plot(u0,mathcal_B)

    ax.axhline(y=0,linestyle='--',color='k')

    ax.set_xlabel('$u_0$')
    ax.set_ylabel(r'Nonlinearity Coefficient $\mathcal{B}$')

    ax.legend(A_array,title='$A$')

    texplot.savefig(fig,'../Figures/Mathcal-B')
