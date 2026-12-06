# -*- coding: utf-8 -*-
"""
Created on Tue Oct 29 13:10:40 2024

@author: sieben01
"""
import sys
import os
import json
import numpy as np
from scipy.io import savemat
import time

import asyncio
import nest_asyncio
import nea_tools

from Route import load_FullTLRoute, create_route_from_params


class TLHandler:
    def __init__(self,contact_TA_percentage,save_filepath="",verbose=False):
        self.connected = False
        self.name = "TriangleLissajous"
        self.contact_TA_percentage = contact_TA_percentage
        self.savepath = save_filepath
        self.verbose = verbose
        self.saveforms = ["numpy","matlab"]
        self.scan = None

    def connect_to_neasnom(self, host, fingerprint, path_to_dll):
        """
        Connects to the specified neaSNOM system
        Parameters
        ----------
        host : string
            Host name. I believe it's not truly needed anymore in the newest SDK version
        fingerprint : string
            fingerprint of the SNOM that is being connected to.
        path_to_dll : string
            path to the location of the dll files of the SDK.
        Returns
        -------
        context
            neaspec context variable
        nea
            Nea.Client.SharedDefinitions
        approach_sample
            approach_sample function
        depart_sample
            depart_sample function
        """
        print(host)
        print(fingerprint)
        print(path_to_dll)
        if "nea_tools" not in sys.modules:
            return False
    
        loop = asyncio.get_event_loop()
        nest_asyncio.apply(loop)
        loop.run_until_complete(nea_tools.connect(host, fingerprint, path_to_dll))
        try:
            import Nea.Client.SharedDefinitions as nea
            from neaspec import context
            from nea_tools.logic import approach_sample, depart_sample
            from nea_tools.logic import scan  
            self.context = context
            self.nea = nea
            self.approach_sample = approach_sample
            self.depart_sample = depart_sample
            self.scan = scan
            self.connected = True
        except ModuleNotFoundError:
            raise ConnectionError('Connection refused or timeout. Retry to connect again.')
        return context, nea, approach_sample, depart_sample
    
    def disconnect_from_neasnom(self):
        """
        Retracts the tip from the sample and disconnects the connection to the neaSNOM system. Should always be used once a script is complete
        """
        self.depart_sample()
        print('\nDisconnecting')
        nea_tools.disconnect()
        self.connected = False
    

    def load_route(self, filepath):
        """
        Loads a route from a file
        Parameters
        ----------
        parameters : TYPE
            DESCRIPTION.

        """
        self.route = load_FullTLRoute(filepath)
        return self.route
    
    def create_TLroute_from_params(self, parameters):
        """
        Creates a route from a parameter dictionary. See RouteGeneration - example.py for usage, or the TL_measurement_example.ipynb script
        Parameters
        ----------
        parameters : dict
            parameter dict for the full TL route.
        Returns
        -------
        FullTLRoute
            The constructed route object.

        """
        self.route = create_route_from_params(parameters)
        return self.route
    
    def insert_storyboard(self) -> int:
        """
        Writes new Storyboard to database. Returns storyboard id
        Should be done only once, save and reuse id. Id is also written to global variable last_id
        """
        global last_id
        last_id = None
        storyboard = {
            "Inputs" : {
                # Possible options:
                # "NoDataAcquisition", "Daq_1024_2500ksps", "Daq_2048_5Msps", "Daq_4096_10Msps", 
                #  enable A and B only if second neaDAQ installed
                "Mechanical" : "Daq_1024_2500ksps",
                "Optical" : "Daq_1024_2500ksps",
                "A" : "Daq_1024_2500ksps",
            },

            "Channels" : {
                "Mechanical" : 
                    """ 
                    var v[6];
                    for (var n := 0; n < 6; n += 1) {
                        switch {
                            case n == 0 : v[n] := demodulateAtFrequency(n * HeadFrequency); 
                            default : v[n] := demodulateAtFrequency(n * HeadFrequency) * scaling;
                        }
                        
                    }
                    return [v];
                    """,
                "Optical": 
                    """ 
                    var v[6];
                    for (var n := 0; n < 6; n += 1) {
                        v[n] := demodulateAtFrequency(n * HeadFrequency)
                    }
                    return [v];
                    """,
                "Electrical":
                    """
                    return [AveragedX+sqrt(-1)*AveragedY];
                    """,
            },
            
            "PID" : {
                "Z" : {
                    "Setpoint":"RegulatorZ.MaximalPossibleSetpoint * RegulatorZ.RelativeSetpoint",
                    "Input"   :"abs(UnaveragedMechanical[1])",
                    
                    }
            },

            "GlobalVariables": {
                "scaling"   : "readFromSettings('calibration', 'm1a-scaling')",
                "scantime":self.route.scantime*1000,
                "num_points":self.route.num_points,
                "fx":self.route.freq_factors[0],
                "fy":self.route.freq_factors[1],
                "fm":self.route.freq_factors[2],
                "z_min":self.route.z_min,
                "z_max":self.route.z_max

            },

            "Transitions": {
                "smooth_transition_x": {
                    "Velocity": 1,
                    "Acceleration": 1,
                    "Deceleration": 1,
                },
                "smooth_transition_y": {
                    "Velocity": 1,
                    "Acceleration": 1,
                    "Deceleration": 1,
                },
                "smooth_transition_m":{
                    "Velocity": 10,
                    "Acceleration": 10,
                    "Deceleration": 10,
                },

            },
            
            "Scan": {
                "RegulatedZ": "Mandatory",
                "Outcome": "Forth",
                "StartPixel": "First", 
                "Arriving": {
                    "M": """
                    return [smooth_transition_m(UnaveragedM, z_min)];
                    """
                },
                "MovingForward": {
                    "XY": """
                        var progress := Scan.Time/scantime;
                        var target_x := Scan.Size.X*2*abs(progress*fx - trunc(progress*fx+1/2))+Scan.Center.X-Scan.Size.X/2;
                        var target_y := Scan.Size.Y*2*abs(progress*fy - trunc(progress*fy+1/2))+Scan.Center.Y-Scan.Size.Y/2;
                        if (progress > 1) Scan.End();
                        return [smooth_transition_x(UnaveragedX,target_x),smooth_transition_y(UnaveragedY,target_y)];
                    """,
                    "M":"""
                        var progress := Scan.Time/scantime;
                        var target_m := (z_max-z_min)*2*abs(progress*fm - floor(progress*fm+1/2))+z_min;

                        return [smooth_transition_m(UnaveragedM, target_m)];
                    """,
                    "RowColumnDepth":"""
                        var x_trunc :=  trunc(Scan.Time/scantime*num_points/10000);
                        var y_trunc := trunc(Scan.Time/scantime*num_points-x_trunc*10000);
                        return [x_trunc,y_trunc,0]; 
                    """
                },

                "Departing": {
                    "XY" : """
                        return [
                            smooth_transition_x(UnaveragedX,Scan.Center.X),
                            smooth_transition_y(UnaveragedY,Scan.Center.Y)
                        ];
                        """
                }
            }
        }
                        # var target_m := z_max*2*abs(progress*fm - floor(progress*fm+1/2))+z_min;

        insert_task = self.context.Database.InsertStoryboard(json.dumps(storyboard), "TriangleLissajous")
        storyboard_id = insert_task.Result
        last_id = storyboard_id
        return storyboard_id

    def set_scanparameters(self):
        """
        Sets the scan parameters from the route object (NEEDS to have been loaded before) as a dictionary usable for the storyboard insertion
        Returns
        -------
        global_params : dict
            dictionary containing most of the information needed to run the storyboard (all that pertains to things in neaScan, and not to the routes themselves).

        """
        global_params = {}
        global_params["PhysicalOffsetX"] = self.route.center[0]
        global_params["PhysicalOffsetY"] = self.route.center[1]
        global_params["PhysicalSizeX"] = self.route.sizex
        global_params["PhysicalSizeY"] = self.route.sizey
        global_params["Name"] = self.name
        global_params["TargetResolutionWidth"] = 10000
        global_params["TargetResolutionHeight"] = int(np.ceil(self.route.num_points/10000)+0.5)
        global_params["TargetMillisecondsPerPixel"] = self.route.integration_time
        global_params["Angle"] = self.route.angle
        self.global_params = global_params
        return global_params

        
    def run(self):
        """
        Runs the measuremetn. Only use if the route is already loaded, there is a connection to the neaSNOM and the system is ready to measure.
        Saves the route to the savepath set before (or in the folder the script is executed in)
        Returns
        -------
        dict
            dictionary containing the data (in different demodulation orders).

        """
        self.depart_sample()
        self.approach_sample(self.contact_TA_percentage)

        start_time = time.time()
        current_id = self.insert_storyboard()
        print("Current storyboard ID =",current_id)
        
        global_params = self.set_scanparameters()
        with self.scan.Storyboard(current_id,**global_params) as storyboard_scan:
            print("Starting Storyboard with id =",current_id)

            storyboard_scan.scanparameters.Metadata.GlobalVariables.Add("scantime",str(self.route.scantime*1000))
            storyboard_scan.scanparameters.Metadata.GlobalVariables.Add("num_points",str(self.route.num_points))
            storyboard_scan.scanparameters.Metadata.GlobalVariables.Add("fx",str(self.route.freq_factors[0]))
            storyboard_scan.scanparameters.Metadata.GlobalVariables.Add("fy",str(self.route.freq_factors[1]))
            storyboard_scan.scanparameters.Metadata.GlobalVariables.Add("fm",str(self.route.freq_factors[2]))
            storyboard_scan.scanparameters.Metadata.GlobalVariables.Add("z_min",str(self.route.z_min))
            storyboard_scan.scanparameters.Metadata.GlobalVariables.Add("z_max",str(self.route.z_max))
            if self.verbose:
                print("with scan parameters",storyboard_scan.scanparameters)
                print("scantime",storyboard_scan.scanparameters.Metadata.GlobalVariables["scantime"])
                print("z_min",storyboard_scan.scanparameters.Metadata.GlobalVariables["z_min"])
                print("z_max",storyboard_scan.scanparameters.Metadata.GlobalVariables["z_max"])
                try:
                    print("integration time",storyboard_scan.scanparameters.Metadata.GlobalVariables["TargetMillisecondsPerPixel"])
                except:
                    print("integration time display doesn't work like that")
            storyboard_scan.scan()
            storyboard_scan.wait_for_scan()
        time.sleep(1)
        path_var = "Storyboard_" + str(current_id)
        try:
            print("Am trying to create dir",self.savepath+path_var)
            os.mkdir(self.savepath+path_var) 
        except:
            print("Could not create save directory")
        try:
            self.scan = storyboard_scan
            o2a = storyboard_scan.data["O2A"]
            if self.verbose:
                print("Storyboard results shape",np.shape(o2a))
                print("O2A - first ten", o2a[0,:10])
            for key in storyboard_scan.data.keys():
                if "numpy" in self.saveforms:
                    np.save(self.savepath+path_var+"/"+path_var+"_"+key,storyboard_scan.data[key])
            if "matlab" in self.saveforms:
                savemat(self.savepath+path_var+"/"+path_var+".mat",storyboard_scan.data)
        
        except KeyError:
            print("KeyError")
            pass
        self.route.save(self.savepath+path_var+"/RouteInfo.json")
        print("Time elapsed:",str(time.time()-start_time))
        self.depart_sample()
        return storyboard_scan.data
