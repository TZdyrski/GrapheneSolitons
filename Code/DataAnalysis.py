#!/usr/bin/env python3
# DataAnalysis.py
import scipy as sp
import numpy as np
from cycler import cycler
from scipy.fftpack import diff as psdiff
from scipy.integrate import trapz, solve_ivp
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter,MultipleLocator
import texplot

### Debug options
plot_decay = False
plot_snapshots = False
plot_entropy = False
plot_int_entropy = False

### Set global parameters
## Conversion factors
um_to_cm = 1e-4 # um to cm
ns_to_ps = 1e3 # ns to ps

## Physical parameters from calculation of coeffs (for printing units)
c1 = 1.0
eps = 0.1
vF_um_ns = 1e3 # 10^6 m/s in um/ns
k_B_J_per_K = 1.3806e-23 # boltzmann constant in J/K

lRef_um = 0.5 # 500 nm = 0.5 um
entropy_div_coeff = 0.0431 # dimensionless coefficient (eg v0^2/n0^2/T0*eta) of partial_x n_1 for entropy

xUnits_um = eps**(-7/4)*lRef_um # characteristic length in um
tUnits_ns = eps**(-7/4)*lRef_um/vF_um_ns # characteristic time in ns
nUnits_per_cm_sq = eps/(lRef_um*um_to_cm)**2 # characteristic density in cm^(-2)
sDivUnits_J_per_K_per_cm_cub = eps**(21/4)/(lRef_um*um_to_cm)**3*k_B_J_per_K # characteristic entropy density divergence in J/K/cm^3
sDivIntUnits_J_per_K_per_cm_sq = eps**(7/2)/(lRef_um*um_to_cm)**2*k_B_J_per_K # characteristic entropy density in J/K/cm^2

## Physical parameters

# sqrt(C/B) = width
# A/B*sqrt(C/B) width/speed=travel time
# A/G*C/B = decay time
# G/sqrt(B*C) = travel time/decay time

A=0.88
B=-0.70
C=-0.060
G=0.53
F=-1.1

## Relevant timescales
decay_time = abs(sp.float64(A)/G*C/B)
travel_time = abs(A/B)*sp.sqrt(abs(C/B))
char_time = min(decay_time,travel_time)

## Code parameters
xMax = 40.*sp.sqrt(abs(C)/abs(B)) # Length of space domain
xOffset = -8*sp.sqrt(abs(C)/abs(B)) # Offset origin from display window
xNum = 4*128 # Number of space points
tMax = 14*char_time # Length of time domain
tNum = 501 # Number of time points

## Plotting parameters
snapshot_ts = sp.array([0,3,6,9,12])*char_time # Times to plot snapshots
entropy_ts = sp.array([0,3,6,9,12])*char_time # Times to plot entropy
xWin = sp.array([-17.5,20])*sp.sqrt(abs(C)/abs(B))+xOffset # [xMin, xMax]

# Mathcal_B values
mathcal_B_d = 2 # spatial dimension
mathcal_B_n0_array = sp.array([0.5,1,1.5,2]) # densities $n_0$ to print
mathcal_B_A = sp.linspace(0,2,100) # Range of electrostatic $A$ to print

# Convert plotting times to indices
snapshot_ts_indxs = sp.floor(sp.array(snapshot_ts)*tNum/tMax).astype(int)
entropy_ts_indxs = sp.floor(sp.array(snapshot_ts)*tNum/tMax).astype(int)

# Make parameters cleaner
snapshot_ts = sp.around(snapshot_ts,1)
entropy_ts = sp.around(entropy_ts,1)

## Define independent variables
dx = xMax / (xNum - 1.0)
x = np.linspace(-0.5*xMax+xOffset, (0.5-1.0/xNum)*xMax+xOffset, xNum)
t = np.linspace(0, tMax, tNum)

## Color cycle
num_lines = max(snapshot_ts.size,entropy_ts.size) # Number of lines
new_colors = [plt.get_cmap('YlGnBu')(1. * (i+2)/(num_lines+2)) for i in
        reversed(range(num_lines))] # add 2 to numerator and denominator
                                    # so we don't go all the way to 0
                                    # (it's too light to see)
linestyles = [*((0,(3+i,i)) for i in range(num_lines))]
plt.rc('axes', prop_cycle=(cycler('color', new_colors) +
                           cycler('linestyle', linestyles)))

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


# Set the initial conditions of the disturbance
nDistInit = 1/sp.cosh(sp.sqrt(abs(B)/abs(C)/12)*x)**2*sp.sign(B*C)

print("Computing the solution.")
# Calculate solution, n1(t), and add to n0
n1 = c1*kdv_solution(nDistInit, t, xMax)
sol = 1+eps*n1

print("Computing the entropy.")
# Use n1 since we've already accounted for factors of epsilon in sDivUnits_J_per_K_per_cm_cub
entropy = entropy_div_coeff*sp.gradient(n1,dx,axis=0)**2

int_entropy = sp.integrate.trapz(entropy,dx=dx,axis=0)

# Set x limits
x = sp.ma.masked_outside(x,*xWin)

print("Plotting.")

if(plot_decay):

    # Generate mesh
    T,X = np.meshgrid(t,x)
    tmask,xmask = np.meshgrid(sp.ma.getmaskarray(t),sp.ma.getmaskarray(x))

    # Initialize figure
    fig, ax = texplot.new3Dfig(1.0,columnWidth=True)

    lineWidth = plt.rcParams['lines.linewidth']
    axLineWidth = plt.rcParams['axes.linewidth']
    gridLineWidth = plt.rcParams['grid.linewidth']

    # Manually apply mask; surface plots don't respect masked x/y
    # coordinates
    sol_ma = sol
    sol_ma[sp.where(xmask | tmask)] = sp.nan
    # Also mask coordinates so limits readjust
    T[sp.where(xmask | tmask)] = sp.nan
    X[sp.where(xmask | tmask)] = sp.nan

    # Make axis panes completely opaque to prevent rasterization
    ax.w_xaxis.set_pane_color((0.95,0.95,0.95,1))
    ax.w_yaxis.set_pane_color((0.95,0.95,0.95,1))
    ax.w_zaxis.set_pane_color((0.95,0.95,0.95,1))

    ax.plot_wireframe(tUnits_ns*ns_to_ps*T,xUnits_um*X,
            nUnits_per_cm_sq*sol_ma,rcount=50,ccount=50,linewidth=0.5*lineWidth)

    ax.ticklabel_format(axis='z',style='sci',scilimits=(8,8))
    ax.set_proj_type('ortho')

    # Move exponential offset into label
    fig.savefig('{}.eps'.format('../Decay')) # Draw figure to generate offsetText
    ax.zaxis.offsetText.set_visible(False)
    offset = ax.zaxis.get_offset_text().get_text()
    # Convert string $\times10^{x}$ to $ex$ for sinuitx
    offsetNum = offset.replace('$','').replace(r'\times','').replace('{','').replace('}','').replace(r'10^','e')

    ax.set_xlabel(r'Time $t$ (\si{\pico\second})',labelpad=0)
    ax.set_ylabel(r'Distance $x$ (\si{\micro\meter})',labelpad=0)
    ax.set_zlabel(r'Charge Density $n$ $\bigl(\SI{'+offsetNum+r'}{\per\centi\meter\squared}\bigr)$',labelpad=-4)
    ax.set_title('Decay of KdV-Burgers Soliton')

    # Decrease grid line thickness by 0.5
    ax.xaxis._axinfo['grid']['linewidth'] = 0.5*gridLineWidth
    ax.yaxis._axinfo['grid']['linewidth'] = 0.5*gridLineWidth
    ax.zaxis._axinfo['grid']['linewidth'] = 0.5*gridLineWidth

    # Decrease axis line thickness by 0.5
    ax.xaxis.line.set_linewidth(0.5*axLineWidth)
    ax.yaxis.line.set_linewidth(0.5*axLineWidth)
    ax.zaxis.line.set_linewidth(0.5*axLineWidth)

    # Decrease tick line thickness by 0.5
    ax.xaxis._axinfo['tick']['linewidth'] = 0.5*lineWidth
    ax.yaxis._axinfo['tick']['linewidth'] = 0.5*lineWidth
    ax.zaxis._axinfo['tick']['linewidth'] = 0.5*lineWidth

    # Decrease padding between axis and ticks
    ax.xaxis.set_tick_params(pad=-2)
    ax.yaxis.set_tick_params(pad=-2)
    ax.zaxis.set_tick_params(pad=-1)

    # Raise z-axis ticks
    for lab in ax.zaxis.get_ticklabels():
        lab.set_verticalalignment('center')

    # Zoom in slightly
    ax.dist = 9.5

    fig.set_tight_layout({'rect':(-0.14,0.02,0.91,1.06)})

    # Decrease the number of major tick marks to prevent overcrowding
    ax.yaxis.set_major_locator(MultipleLocator(100))

    texplot.savefig(fig,'../Decay')

if(plot_snapshots):
    # Initialize figure
    fig, ax = texplot.newfig(0.9)

    # Decrease figure height
    figsize = fig.get_size_inches()
    fig.set_size_inches([figsize[0],figsize[1]*0.75])

    ax.plot(xUnits_um*x,nUnits_per_cm_sq*sol[:,snapshot_ts_indxs])
    ax.annotate('$u_0$', xy=(0.1,0.8), xycoords="axes fraction")
    ax.annotate('', xy=(0.2,0.7), xytext=(0.02,0.7),
            xycoords="axes fraction", arrowprops={'arrowstyle': '<-'})

    # Move exponential offset into label
    fig.savefig('{}.eps'.format('../Snapshots')) # Draw figure to generate offsetText
    ax.yaxis.offsetText.set_visible(False)
    offset = ax.yaxis.get_offset_text().get_text()
    # Convert string $\times10^{x}$ to $ex$ for sinuitx
    offsetNum = offset.replace('$','').replace(r'\times','').replace('{','').replace('}','').replace(r'10^','e')

    ax.set_xlabel(r'Distance $x$ (\si{\micro\meter})')
    ax.set_ylabel(r'Charge Density $n$ $\bigl(\SI{'+offsetNum+r'}{\per\centi\meter\squared}\bigr)$')
    ax.set_title('Density Profile at Successive Times')

    ax.legend(sp.around(tUnits_ns*ns_to_ps*snapshot_ts,1), title=r'Time $t$ (\si{\pico\second})')

    texplot.savefig(fig,'../Snapshots')

if(plot_entropy):

    # Initialize figure
    fig, ax = texplot.newfig(0.9, 2,sharex=True,sharey=False)

    ax[0].plot(xUnits_um*x,sDivUnits_J_per_K_per_cm_cub*entropy[:,entropy_ts_indxs])
    ax[1].plot(xUnits_um*x,nUnits_per_cm_sq*sol[:,entropy_ts_indxs])

    # Move exponential offset into label
    fig.savefig('{}.eps'.format('../Entropy')) # Draw figure to generate offsetText
    ax[0].yaxis.offsetText.set_visible(False)
    offset = ax[0].yaxis.get_offset_text().get_text()
    # Convert string $\times10^{x}$ to $ex$ for sinuitx
    offsetNum0 = offset.replace('$','').replace(r'\times','').replace('{','').replace('}','').replace(r'10^','e')

    # Move exponential offset into label
    fig.savefig('{}.eps'.format('../Entropy')) # Draw figure to generate offsetText
    ax[1].yaxis.offsetText.set_visible(False)
    offset = ax[1].yaxis.get_offset_text().get_text()
    # Convert string $\times10^{x}$ to $ex$ for sinuitx
    offsetNum1 = offset.replace('$','').replace(r'\times','').replace('{','').replace('}','').replace(r'10^','e')

    ax[1].set_xlabel(r'Distance $x$ (\si{\micro\meter})')
    ax[0].set_ylabel(r'\begin{tabular}{c}Entropy \\ Production $\partial_{\mu} s^{\mu}$ \\ $\bigl(\SI{'+offsetNum0+r'}{\joule\per\kelvin\per\centi\meter\cubed}\bigr)$\end{tabular}')
    ax[1].set_ylabel(r'\begin{tabular}{c}Charge \\ Density $n$ \\ $\bigl(\SI{'+offsetNum1+r'}{\per\centi\meter\squared}\bigr)$\end{tabular}')
    ax[0].set_title('Entropy Production and Charge Density')

    ax[0].legend(sp.around(tUnits_ns*ns_to_ps*entropy_ts,1), title=r'Time $t$ (\si{\pico\second})')

    ax[0].annotate('a)', xy=(0.02,0.8), xycoords="axes fraction")

    ax[1].annotate('b)', xy=(0.02,0.8), xycoords="axes fraction")
    ax[1].annotate('$u_0$', xy=(0.1,0.6), xycoords="axes fraction")
    ax[1].annotate('', xy=(0.2,0.5), xytext=(0.02,0.5),
            xycoords="axes fraction", arrowprops={'arrowstyle': '->'})

    fig.tight_layout()

    texplot.savefig(fig,'../Entropy')


if(plot_int_entropy):

    # Initialize figure
    fig, ax = texplot.newfig(0.9)

    # Decrease figure height
    figsize = fig.get_size_inches()
    fig.set_size_inches([figsize[0],figsize[1]*0.75])

    ax.plot(tUnits_ns*ns_to_ps*t,sDivIntUnits_J_per_K_per_cm_sq*int_entropy)
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0,0))

    # Move exponential offset into label
    fig.savefig('{}.eps'.format('../Int-Entropy')) # Draw figure to generate offsetText
    ax.yaxis.offsetText.set_visible(False)
    offset = ax.yaxis.get_offset_text().get_text()
    # Convert string $\times10^{x}$ to $ex$ for sinuitx
    offsetNum = offset.replace('$','').replace(r'\times','').replace('{','').replace('}','').replace(r'10^','e')

    ax.set_xlabel( r'Time $t$ (\si{\pico\second})')
    ax.set_ylabel(r'\begin{tabular}{c}Entropy Production $\int \partial_{\mu} s^{\mu} \dd{x}$ \\ $\bigl(\SI{'+offsetNum+r'}{\joule\per\kelvin\per\centi\meter\squared}\bigr)$\end{tabular}')
    ax.set_title('Total Instantaneous Entropy Production')

    texplot.savefig(fig,'../Int-Entropy')
