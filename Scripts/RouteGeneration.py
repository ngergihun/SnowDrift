# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 15:15:24 2024

@author: sieben01
"""
import numpy as np
import matplotlib.pyplot as plt
from Route import FullTLRoute

def plot_1d(t, route, plot_axis,figax = None):
    """
    Plots a route (note: NOT a route object, but its attribute) along one axis
    plot_axis determines which axis it is. Accepted are some strings (see below) or 0,1,2 (corresponding to x, y, IF)
    """
    if plot_axis in ["x","X"]:
        plot_axis = 0
    elif plot_axis in ["y","Y"]:
        plot_axis = 1
    elif plot_axis in ["z","Z","M","m","if","IF"]:
        plot_axis = 2
    if plot_axis == 0:
        label="X [µm]"
    elif plot_axis == 1:
        label = "Y [µm]"
    else:
        label = "Interferometer position [µm]"
    if figax:
        fig, ax = figax
    else:
        fig, ax = plt.subplots(1,1)
    ax.plot(t,route[:,plot_axis],color="black")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(label)
    return fig, ax

def plot_2d(route, axes,hist=False,figax=None,bins=150):
    """
    Plots a route (note: NOT a route object, but its attribute) in 2D, i.e. projected onto the plane spanned by two of the axes
    axes are the axes which span the plane of interest. A iterable of two values is assumed, where some strings or 0,1,2 (corresponding to x,y, IF) are accepted 
    hist determines if the histogrammed density of points is plotted in addition to the 2d-route-projection
    if anything other than None or False is passed to c a colorbar is added ("Time" or "Voxel" also introduce "Voxel Number" as the label if no caxlabel is passed)
    caxlabel is the label of the colorbar
    figax can be passed an iterable of a figure and axis in which to plot, otherwise new ones are created
    Returned are the figure and axis in which plot_2d plots.
    """
    axes = [0 if item in ["x"," X"] else item for item in axes]
    axes = [1 if item in ["y","Y"] else item for item in axes]
    axes = [2 if item in ["M","m","if","IF"] else item for item in axes]
    labels_dict = {"0":"X [µm]","1":"Y [µm]","2":"Interferometer position [µm]"}
    labels = [labels_dict[str(item)] for item in axes]
    if figax:
        fig, ax = figax
    else:
        fig, ax = plt.subplots(1,1)
        
    ax.plot(route[:,axes[0]],route[:,axes[1]],color="black")
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    if not 2 in axes:
        ax.set_aspect("equal")
    if hist:
        plot_2d_hist(route, axes ,figax = None,bins=bins)
    return fig, ax

def plot_2d_hist(route, axes ,figax = None,bins=150):
    """
    Plots the 2d density histogram for the projection of the route (note: NOT a route object, but its attribute) onto two axes
    For the parameter documentation see plot_2d
    bins is simply the histogram binning, as defined by matplotlib
    """
    axes = [0 if item in ["x"," X"] else item for item in axes]
    axes = [1 if item in ["y","Y"] else item for item in axes]
    axes = [2 if item in ["M","m","if","IF"] else item for item in axes]
    labels_dict = {"0":"X [µm]","1":"Y [µm]","2":"Interferometer position [µm]"}
    labels = [labels_dict[str(item)] for item in axes]
    if figax:
        fig, ax = figax
    else:
        fig, ax = plt.subplots(1,1)
    pos = ax.hist2d(route[:,axes[0]],route[:,axes[1]],bins=bins)
    fig.colorbar(pos[3],ax=ax,label="# in pixel")
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    if not 2 in axes:
        ax.set_aspect("equal")
    return fig, ax

def plot_3d(route, fig=None):
    """
    Plots the passed route (note: NOT a route object, but its attribute) in 3D. Fig takes a matplotlib figure to add a subplot to, if None a new new one is created
    """
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(route[:,0],route[:,1],route[:,2],color="black")
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("y [µm]")
    ax.set_zlabel("Interferometer position [µm]")
    return fig, ax


def test_Route(route,verbose = True):
    """
    Takes a route (object) and prints and returns its subsampling percentage
    Parameters
    ----------
    route : Route-type object with an implemented get_filled() method
    verbose : bool, optional
        Prints the info only if true. The default is True.
    Returns
    -------
    percentage : float
        Subsampling percentage.

    """
    percentage = np.size(np.where(route.get_filled()!=0)[0])/np.size(route.get_filled())*100
    if verbose:
        print("Subsampling percentage: {:.4f} %".format(percentage))
    return percentage

def create_TLroute_from_params(parameters):
    """
    Parameters
    ----------
    parameters : dict
        Parameter dict. See the example script for information (which follows the general FullTLRoute attributes).
    Returns
    -------
    route : FullTLRoute
        Calculated FullTLRoute object.

    """
    route = FullTLRoute(parameters["num_points"], parameters["sizex"], parameters["sizey"], parameters["z_min"], parameters["z_max"], parameters["pixel_res"], parameters["freq_factors"], parameters["scantime"],angle=parameters["angle"],phase_offsets = parameters["phase_offsets"],center=parameters["center"])
    return route

def test_TLRoute(parameters,figverbose=True,textverbose=True):
    """
    Calculates the subsampling percentage of a given route based on a parameter dict.
    Optionally plots a lot of information about it.
    Parameters
    ----------
    parameters : dict
        Parameter dict. See the example script for information (which follows the general FullTLRoute attributes).
    figverbose : bool, optional
        Plots lots of info in 1,2 and 3d. The default is True.
    textverbose : bool, optional
        If true prints subsampling percentage. The default is True.
    Returns
    -------
    percentage : float
        Subsampling percentage.
    route : FullTLRoute
        Constructed route.

    """
    route = create_TLroute_from_params(parameters)
    route.print_route_info()

    if figverbose:
        plot_3d(route.route)
        plot_1d(np.linspace(0,route.num_points,route.num_points),route.route,"x")
        plot_1d(np.linspace(0,route.num_points,route.num_points),route.route,"y")
        plot_1d(np.linspace(0,route.num_points,route.num_points),route.route,"m")
    
        plot_2d(route.route,["x","y"],hist=False,bins=600)
        plot_2d(route.route,["x","M"],hist=False)
        plot_2d(route.route,["y","M"],hist=False)
    
        plot_2d_hist(route.route, ["x","y"],bins=[30,20])
        plot_2d_hist(route.route, ["x","m"],bins=[30,20])
        plot_2d_hist(route.route, ["y","m"],bins=[30,20])

    percentage = test_Route(route,verbose=textverbose)
    return percentage, route

def test_TLRoute_variation(parameters, step_numbers, perc_variations, textverbose=False):
    """
    Varies x, y and z frequencies in a grid given by the parameters to find the one with the best subsampling percentage.
    
    Parameters
    ----------
    parameters : dict
        Parameter dictionary, see e.g. the example script for usage. Describes the "central-frequencies" route.
    step_numbers : list of ints
        Number of steps in frequency in all three dimensions.
    perc_variations : list of floats
        Variation range as a fraction (i.e. 0.1 for -5 to +5% variation) of the frequencies in all three dimensions.
    textverbose : bool, optional
        Prints the current step and corresponding subsampling percentage for each step. The default is False.

    Returns
    -------
    OptimizedRoutesInfo object
        Contains the optimized Route (opt_route), the corresponding percentage (opt_percentage), the list of all percentages (percentages_list) and the list of all freq_factors (factors_list).
    """
    class OptimizedRoutesInfo:
        def __init__(self, opt_route, opt_percentage, percentages_list, factors_list):
            self.opt_route = opt_route
            self.opt_percentage = opt_percentage
            self.percentages_list = percentages_list
            self.factors_list = factors_list

    percentages = np.zeros(step_numbers)
    factors_list = []
    for i in range(step_numbers[0]):
        factors_list.append([])
        for j in range(step_numbers[1]):
            factors_list[i].append([])
            for k in range(step_numbers[2]):
                print("Step {:d}/{:d}".format(i*step_numbers[1]*step_numbers[2]+j*step_numbers[2]+k,step_numbers[0]*step_numbers[1]*step_numbers[2]))
                factors = [(1-perc_variations[0]/2+i*perc_variations[0]/step_numbers[0]),
                           (1-perc_variations[1]/2+j*perc_variations[1]/step_numbers[1]),
                           (1-perc_variations[2]/2+k*perc_variations[2]/step_numbers[2])]
                freqs = [parameters["freq_factors"][0]*factors[0],
                        parameters["freq_factors"][1]*factors[1],
                        parameters["freq_factors"][2]*factors[2],               
                         ]
                route = FullTLRoute(parameters["num_points"], parameters["sizex"], parameters["sizey"], parameters["z_min"], parameters["z_max"], parameters["pixel_res"], freqs, parameters["scantime"],angle=parameters["angle"],phase_offsets = parameters["phase_offsets"],center=parameters["center"])
                if textverbose:
                    print("Step:",i,j,k)
                percentage = test_Route(route,verbose=textverbose)

                percentages[i,j,k] = percentage
                factors_list[i][j].append(factors)
    opt_ind = np.where(percentages == np.min(percentages))
    factors = factors_list[opt_ind[0][0]][opt_ind[1][0]][opt_ind[2][0]]
    freqs = [parameters["freq_factors"][0]*factors[0],
            parameters["freq_factors"][1]*factors[1],
            parameters["freq_factors"][2]*factors[2],               
             ]
    print(factors, freqs)
    opt_route = FullTLRoute(parameters["num_points"], parameters["sizex"], parameters["sizey"], parameters["z_min"], parameters["z_max"], parameters["pixel_res"], freqs,parameters["scantime"],angle=parameters["angle"],phase_offsets = parameters["phase_offsets"],center=parameters["center"])
    return OptimizedRoutesInfo(opt_route, np.min(percentages), percentages, factors_list)



