# -*- coding: utf-8 -*-
"""
Created on Mon Oct 28 16:00:10 2024

@author: sieben01
"""

import numpy as np
import json

version = "1.0"

def triangle(f,t_0,sizex = 1):
    """
    Creates a periodic triangular signal
    f is the frequency, t_0  a time-shift (i.e. a phase shift)
    sizex is the extent of the signal
    """
    return lambda t:sizex*(2*np.abs( (t-t_0)*f - np.floor((t-t_0)*f+1/2)   ))

class Route:
    """
    Class containing the bare minimum of information for any route
    """
    def __init__(self, num_points,angle=0,scantime=1):
        """
        Parameters
        ----------
        num_points : int
            Number of points in the route.
        angle : float, optional
            Rotation angle under which is measured. Consistent with the one used in neaSCAN. The default is 0.
        scantime : float, optional
            Measurement time in seconds. The default is 1.
        """
        self.num_points = num_points
        self.route = []
        self.scantime = scantime
        self.angle = angle
        self.timetrace = None
        
    def print_Voxel(self):
        """Prints the time taken per Voxel. Should match with the integration time, in ms"""
        print("Time per Voxel:","{:.1f} ms".format(self.scantime/self.num_points*1000))

    def get_route_distance(self):
        """Calculates the total distance the route moves over the sample (i.e. the IF-movement is not relevant here)"""
        ret = 0
        for i,p in enumerate(self.route):
            if i == 0:
                continue
            ret = ret + np.sqrt((p[0]-self.route[i-1][0])**2+(p[1]-self.route[i-1][1])**2)
        return ret

    def print_route_info(self):
        """Prints some general information about the route"""
        self.print_Voxel()
        route_dist = self.get_route_distance()
        print("Total distance {:.3f} µm; divided by #points {:.3f} µm; divided by scantime {:.3f} µm/s".format(route_dist,route_dist/self.num_points,route_dist/self.scantime))
        print("Scanspeed of the mirror: {:.3f} µm/s".format(self.freq_factors[2]/self.scantime*(self.z_max-self.z_min)))

    def get_voxelized(self):
        """ Returns the voxel positions of the route. Calculates them first, if they don't exist."""
        print("Not implemented in the base class")
        return False
    
    def get_filled(self):
        """ Returns the filled matrix. Fills it first, if it doesn't exist"""
        print("Not implemented in the base class")
        return False

class TriangleLissajousRouteBase(Route):
    """ Implementation-basis for Triange Lissajous Routes"""
    def __init__(self,num_points, freq_factors, scantime, angle, phase_offsets = [0,0,0]):
        """
        Parameters
        ----------
        num_points : int
            Number of points in the route
        freq_factors : list of three floats
            frequencies (describing how often each edge is reached per scantime) in x, y and mirror.
        scantime : float
            Measurement time in seconds.
        angle : float, optional
            Rotation angle under which is measured. Consistent with the one used in neaSCAN. The default is 0.
        phase_offsets : list of three floats, optional
            Phase offsets in x, y and mirror. The default is [0,0,0].
        """
        super().__init__(num_points,scantime=scantime,angle=angle)
        self.num_points = num_points
        self.freq_factors = freq_factors
        self.phase_offsets = phase_offsets

    def calculate_TriangleLissajousRoute(self,num_points, sizex, sizey, z_min, z_max, freq_factors, phase_offsets = [0,0,0],center = [0.5,0.5]):
        """
        Creates a triangular lissajous route, with num_points points.
        sizex, sizey, z_min, z_max are the physical extensions of the three different axes
        The freq_factors define the frequencies (normalized to the maximum time), phase_offsets the t_0s (see triangle comments)
        center is the center of the scan, and only shifts the route
        """
        if_diff = z_max-z_min
        t = np.linspace(0,int(num_points),int(num_points))
        tdash=t/t[-1]
        gen_funcs = []
        for i, amax in enumerate([sizex,sizey,if_diff]):
            gen_funcs.append(triangle(freq_factors[i],phase_offsets[i],sizex=amax))       
        ret = (gen_funcs[0](tdash)+center[0]-sizex/2,gen_funcs[1](tdash)+center[1]-sizey/2,gen_funcs[2](tdash)+z_min)
        ret = np.array(ret)
        return ret.T


class MinimalTLRoute(TriangleLissajousRouteBase):
    """Implementation needing the absolute minimum of information (i.e. none of the physical information of the route). Essentially a wrapper of the TriangleLissajous class"""
    def __init__(self,num_points, freq_factors, phase_offsets = [0,0,0]):
        super().__init__(num_points, freq_factors,phase_offsets=phase_offsets,scantime=1)
        self.route = self.calculate_TriangleLissajousRoute(num_points, 1, 1, 0, 1, freq_factors = freq_factors, phase_offsets = phase_offsets, center = [0.5,0.5])

    def save(self, filepath):
        """Saves the route to the specified filepath"""
        if not filepath[-5:] == ".json":
            filepath = filepath+".json"
        save_params = {"num_points":self.num_points,"freq_factors":self.freq_factors,"phase_offsets":self.phase_offsets,"angle":self.angle,"scantime":self.scantime}
        with open(filepath, mode="w",encoding="utf-8") as wf:
            json.dump(save_params,wf)

class FullTLRoute(TriangleLissajousRouteBase):
    """ Triangle Lissajous Route class with all of the information"""
    def __init__(self,num_points, sizex, sizey, z_min, z_max, pixel_res, freq_factors, scantime,angle=0,phase_offsets = [0,0,0],center=[50,50]):
        """
        Parameters
        ----------
        num_points : int
            Number of points in the route
        sizex : float
            x-axis extent of the route.
        sizey : float
            y-axis extent of the route.
        z_min : float
            Minimum z-position (interferometer for nanoFTIR) position.
        z_max : float
            Maximum z-position (interferometer for nanoFTIR) position.
        pixel_res : list
            List of the pixel (or more precisely voxel) resolution of the data cube in all three directions. This, together with sizex, sizey, z_min and z_max together determine the physical size of each voxel.
        freq_factors : list of three floats
            frequencies (describing how often each edge is reached per scantime) in x, y and mirror.
        scantime : float
            Measurement time in seconds.
        angle : float, optional
            Rotation angle under which is measured. Consistent with the one used in neaSCAN. The default is 0.
        phase_offsets : list of three floats, optional
            Phase offsets in x, y and mirror. The default is [0,0,0].
        center : list, optional
            List of two floats giving the physical center in x- and y directions (in z this is done indirectly using z_min and z_max). As this is currently used for the neaspec system the default is [50,50].
        """
        super().__init__(num_points, freq_factors, phase_offsets=phase_offsets,scantime=scantime,angle=angle)
        self.sizex = sizex
        self.sizey = sizey
        self.z_min = z_min
        self.z_max = z_max
        self.center = center
        self.p_res = pixel_res
        self.route = self.calculate_TriangleLissajousRoute(num_points, sizex, sizey, z_min, z_max, freq_factors = freq_factors, phase_offsets = phase_offsets,center = center)
        self.voxelized = None
        self.filled = None
        self.timetrace = None
        self.integration_time = self.scantime/self.num_points*1000 #NOTE: scantime is in SECONDS and integration_time is in milliseconds
        
    def calculate_num_points_from_targetPercentage(self,percentage):
        """
        Trivial quality of life calculation to get the number of points to use from the resolution and a target subsampling percentage (give as a decimal).
        Sets and subsequently returns the number of points attribute (num_points)
        """
        self.num_points = self.p_res[0]*self.p_res[1]*self.p_res[2]*percentage
        return self.num_points
    
    def get_voxelized(self):
        """ Returns the voxel positions of the route. Calculates them first, if they don't exist."""
        if self.voxelized is None:
            self.voxelized = self.voxelize()
        return self.voxelized
    
    def get_filled(self):
        """ Returns the filled matrix. Fills it first, if it doesn't exist"""
        if self.filled is None:
            self.filled = self.fill_matrix()
        return self.filled


    def fill_matrix(self):
        """ Fills in the matrix with information from the timetrace attribute. If it doesn't exist, it is first filled with ones. Returns the filled 3D-matrix"""
        voxelized = self.get_voxelized()
        filling = self.timetrace
        self.filled = np.zeros((self.p_res[0],self.p_res[1],self.p_res[2]))
        if self.timetrace is None:
            filling = np.ones(self.num_points)
        for num, p in enumerate(voxelized):
            # print(num,len(self.timetrace,p,filling[num]))
            self.filled[int(p[0]),int(p[1]),int(p[2])] = filling[num]
        return self.filled

    def voxelize(self):
        """Calculates the voxel positions of the route and returns them."""
        self.voxelized = np.zeros((self.num_points,3))
        for num, p in enumerate(self.route):
            p = [p[0]-self.center[0]+self.sizex/2,p[1]-self.center[1]+self.sizey/2,p[2]]
            self.voxelized[num][0] = int(np.round(p[0]/self.sizex*self.p_res[0]-0.5))
            self.voxelized[num][1] = int(np.round(p[1]/self.sizey*self.p_res[1]-0.5))
            self.voxelized[num][2] = int(np.round((p[2]-self.z_min)/(self.z_max-self.z_min)*self.p_res[2]-0.5))
            for i in range(3):
                if self.voxelized[num][i] == -1:
                    self.voxelized[num][i] = 0
        return self.voxelized
        
    def save(self, filepath):
        """
        Saves the route information (but not e.g. the filled 3D matrix, since that is deterministic)
        Parameters
        ----------
        filepath : string
            Path to the save destination. .json is added if it doesn't end in it.
        """
        if not filepath[-5:] == ".json":
            filepath = filepath+".json"
        save_params = {
            "version":version,
            "num_points":self.num_points,
            "freq_factors":self.freq_factors,
            "phase_offsets":self.phase_offsets,
            "sizex":self.sizex,
            "sizey":self.sizey,
            "z_min":self.z_min,
            "z_max":self.z_max,
            "center":self.center,
            "p_res":self.p_res,
            "angle":self.angle,
            "scantime":self.scantime,
            }
        with open(filepath, mode="w",encoding="utf-8") as wf:
            json.dump(save_params,wf)

def load_FullTLRoute(filepath):
    """
    Loads a full Triangle Lissajous Route from a json-file, as create by .save()
    Parameters
    ----------
    filepath : string
        Path to the .json file.
    Returns
    -------
    route : FullTLRoute
        Returns the constructed Route.
    """
    with open(filepath, mode="r",encoding="utf-8") as rf:
        parameters = json.load(rf)
    route = FullTLRoute(parameters["num_points"], parameters["sizex"], parameters["sizey"], parameters["z_min"], parameters["z_max"], parameters["p_res"], parameters["freq_factors"],parameters["scantime"],angle=parameters["angle"],phase_offsets = parameters["phase_offsets"],center=parameters["center"])
    return route

def load_MinimalTLRoute(filepath):
    """    
    Loads a minimal Triangle Lissajous Route
    Parameters
    ----------
    filepath : string
        Path to the .json file.
    Returns
    -------
    route : MinimalTLRoute
        Returns the constructed Route.
    """
    with open(filepath, mode="r",encoding="utf-8") as rf:
        parameters = json.load(rf)
    route = MinimalTLRoute(parameters["num_points"], parameters["freq_factors"],angle=parameters["angle"],phase_offsets = parameters["phase_offsets"])
    return route

def create_route_from_params(parameters):
    """
    Takes a parameter dictionary and creates a full Triangle Lissajous Route
    ----------
    parameters : dict
        Dictionary with keys: num_points, sizex, sizey, z_min, z_max,pixel_res, fre_factors, scantime, angle, phase_offsets, center. 
        These follow the same guidelines as the FullTLRoute parameters
    Returns
    -------
    route : FullTLRoute
        Returns the constructed Route.
    """
    route = FullTLRoute(parameters["num_points"], parameters["sizex"], parameters["sizey"], parameters["z_min"], parameters["z_max"], parameters["pixel_res"], parameters["freq_factors"], parameters["scantime"],angle=parameters["angle"],phase_offsets = parameters["phase_offsets"],center=parameters["center"])
    return route
