#!/usr/bin/env python
# coding: utf-8

# In[1]:
# Parameters
# TODO move these into a config file and write a reader function

PURGE_DELAY = 1 # minutes to wait before starting the scan - purge

SCANNER_POSITION = [50.30, 48.13] # µm - central position of the scan
SCAN_AREA = [1.0, 1.0] # µm - size of the scan
PIXEL_AREA = [67, 67] # number of pixels in x and y direction   
INTEGRATION_TIME = 9.8 # ms per pixel
ROTATION = 0 # rotation of the scan in rad

## Parameters for the Step-Scan

IFG_START_POS = 800
IFG_END_POS = 0
NUM_SCANS = 800 

RESTART_IFG_START_POS = 400 # I restart from +90 relative to the crash so there is overlap to mitigate detector warming and also the purge gets better by the time this finishes
RESTART_IFG_END_POS = 0

DRIFT_IMAGE = "M1A"

# In[2]:


from Scripts.TL_measurement import TLHandler
import numpy as np
import os
import asyncio
import nest_asyncio
import nea_tools
from time import sleep
from time import time
import datetime
import matplotlib.pyplot as plt
from scipy.signal import correlate2d
from copy import deepcopy
from scipy.fftpack import fft2, ifft2, fftshift
import requests

host = "nea-server"
fingerprint = 'af3b0d0f-cdbb-4555-9bdb-6fe200b64b51'
#path_to_dll = r'\\\\nea-server\updates\Application Files\neaSCAN_2_1_11325_0'
path_to_dll = ''



loop = asyncio.get_event_loop()
nest_asyncio.apply(loop)
loop.run_until_complete(nea_tools.connect(host,fingerprint,path_to_dll))

import Nea.Client.SharedDefinitions as nea
from neaspec import context
from nea_tools.logic import approach_sample, depart_sample
from nea_tools.logic import scan


contact_TA_percentage = 0.8
handler = TLHandler(contact_TA_percentage,verbose=True)


# In[3]:


context, nea, approach_sample, depart_sample = handler.connect_to_neasnom(host, fingerprint, path_to_dll)


# In[4]:


# depart_sample()
# approach_sample(contact_TA_percentage)


# In[5]:


from nea_tools import database
from nea_tools.utils.clock import Clock
from nea_tools.utils._system_imports import Windows, System
from nea_tools.lasers import GenericLaser
from nea_tools.utils.baseclasses import Cancelable
from nea_tools.utils.exceptions import IncorrectStateWarning, IncorrectStateError
from nea_tools.utils.events import EventForwarder as _EventForwarder
from nea_tools.utils.events import Event
from nea_tools.datatypes.scanparameters import get_channel_translations
from nea_tools.datatypes.scan import get_scanmode_name
from nea_tools.datatypes.event_types import CallbackType
from nea_tools.utils.connect import is_neascan

class WhiteLightScan(Cancelable):
    '''Provides general methods for starting, pausing and cancelling Scans.
    Custom Parameters can be added to specify the scan. Otherwise default values 
    will be used.
    '''

    @property
    def unique_channels(self) -> "dict[str,str]":
        """Mapping of special channel names channel_name : displayed_name"""
        return get_channel_translations(self.scanmode)

    @property
    def uuid(self) -> System.Guid:
        """Unique identifier used to store scan in/retrieve scan from database."""
        # if not self._events_called:
        #     params = NewScanParametersEvent.get_last_scanparameters()
        #     if params is not None:
        #         warn("Scan without with-statement. Using most recent Uuid", UserWarning)
        #         return params.Uuid
        #     warn("Scan without with-statement. No Uuid available", UserWarning)
        #     return None
        
        return self._uuid

    @property
    def is_completed(self):
        """True if scan was finished"""
        return self._is_completed

    @property
    def pixel_position(self):
        return self._pixel_position

    @property
    def scanparameters(self):
        """ScanParamters used to invoke Logic.Scan"""
        return self._scanparameters

    @property
    def scanmode(self) -> str:
        """ScanMode written to ScanParameters"""
        return self._scanmode

    # @_is_sdk_supported
    def __init__(self, mirror_pos = 0, **custom_parameters):
        # creating new parameters from default
        self._scanparameters = context.Logic.DefaultScanParameters.Spawn()

        self._scanmode = "Whitelight"
        self._scanparameters.ScanMode = nea.ScanMode.Whitelight
        self._scanparameters.PhysicalRangeM = nea.Range()
        self._scanparameters.PhysicalRangeM.Low = mirror_pos
        self._scanparameters.PhysicalRangeM.High = mirror_pos
        self.set_custom_parameters(**custom_parameters)

        self.duration = self.scanparameters.Duration.TotalSeconds
        self._is_completed = False
        self._events_called = False
        self._uuid = None
        self._data = None
        self._pixel_position = None

    def __enter__(self):
        # logging.debug(f'subscribing events {self.events}') #only debug reason
        super().__enter__()
        context.Logic.ScanStarted += self._on_scan_started
        context.Logic.ScanEnded += self._on_scan_ended
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        # if self.is_scanning:
        #     self.cancel_scan()
        context.Logic.ScanStarted -= self._on_scan_started
        context.Logic.ScanEnded -= self._on_scan_ended
        super().__exit__(exception_type, exception_value, traceback)

    def set_custom_parameters(self, **custom_parameters):
        """Writes custom_parameters to underlying scanparamters"""
        for key, value in custom_parameters.items():
            setter = getattr(self._scanparameters, f'set_{key}')
            setter(value)

    # tasks
    def pause_scan(self):
        """Suspend scanning"""
        if not context.Logic.PauseScan.CanExecute():
            raise IncorrectStateError("PauseScan",None,context.Logic.CurrentState)
        context.Logic.PauseScan.Execute()

    def continue_scan(self):
        """Start scan after pausing"""
        if not context.Logic.ContinueScan.CanExecute():
            raise IncorrectStateError("ContinueScan",None,context.Logic.CurrentState)
        context.Logic.ContinueScan.Execute()

    def cancel_scan(self):
        """Abort Scan"""
        if not context.Logic.CancelScan.CanExecute():
            raise IncorrectStateError("CancelScan",None,context.Logic.CurrentState)
        context.Logic.CancelScan.Execute()

    def scan(self):
        """Runs scan using defined or default ScanParameters"""
        # if not context.Logic.Scan.CanExecute(self.scanparameters):
        #     raise IncorrectStateError("Scan", self.scanparameters,context.Logic.CurrentState)
        context.Logic.Scan.Execute(self.scanparameters)

    # Verification Bools
    @property
    def is_prescanning(self):
        '''Shows if prescan was started, no matter if paused or not.'''
        return context.Logic.get_IsPreScanning()

    @property
    def is_scanning(self):
        '''Shows if scan procedure (setting lasers, prescan and scan) is running.'''
        return context.Logic.get_IsScanning()

    @property
    def is_scan_in_progress(self):
        '''Shows if a scan was started, no matter if paused or not.'''
        return context.Logic.get_IsScanInProgress()

    @property
    def is_pausing_scan(self):
        """Determines whether scan is suspended"""
        return context.Logic.get_IsPausingScan()

    # OnEvents
    def _on_scan_started(self, sender, args):
        """Will be called when scan is started"""
        print(f"Started {self.__class__.__name__}")
        self._is_completed = False
        self._events_called = True

    def _on_scan_ended(self, sender, args):
        """Will be called when scan finishes"""
        print(f"Finished Scan with ID <{args.ScanParameters.Uuid}>")
        self._uuid = args.ScanParameters.Uuid
        self._is_completed = args.IsCompleted
        self._pixel_position = args.PixelPosition
        self._scanparameters = args.ScanParameters
        self._events_called = True

    def wait_for_scan(self, timeout: float = None) -> float:
        """
        Makes Python sleep until scan finished and prints remaining scan timscan progress.
        Returns runtime of measurement.
        timeout(float): Method times out after x s. If 0/None, no time out.
        Returns time needed for scan.
        """
        i = 0
        start = time()
        Clock.reset()
        if not timeout:
            timeout = 9999999999

        #TODO: we should remove this progress print, the final one is more than enough.
        while self.is_scanning:
        #     progress = context.Microscope.Py.RouteProgress # TODO: one more reason to crash
        #     t_remain = int((1-progress) * self.duration)
        #     min = int(t_remain//60)
        #     sec = int(t_remain % 60)
        #     if sec < 10:
        #         print(
        #             f'Scanning: {int(progress*100)} %, {min}:0{sec}    ', end='\r')
        #     else:
        #         print(
        #             f'Scanning: {int(progress*100)} %, {min}:{sec}    ', end='\r')
        #     i += 1
            sleep(1)
            # if time() - start > timeout: # we should put a reasonable timeut, otherwise no meaning
            #     print('TimeOut')
            #     return
        scantime = time()-start
        print(f'{self.__class__.__name__} scan finished\t\t', end='\r\r')
        sleep(0.5)  # making sure, everything is finished properly
        return scantime

    async def await_async(self, timeout=None):
        i = 0
        start = time()
        Clock.reset()
        # while self.is_prescanning:
        #     await asyncio.sleep(0.2)
        #     print("Prescanning", Clock.tick(), end="\r")
        # while not self._events_called:
        #     await asyncio.sleep(0.1)
        #     if time()-start > 20:
        #         break
        if not timeout:
            timeout = 9999999999
        while self.is_scanning:
            # print(f'Performing {self.__class__.__name__} scan: {int(start-time()+self.duration)} s    ',end='\r')
            # progress = context.Microscope.Py.RouteProgress
            # t_remain = int((1-progress) * self.duration)
            # min = int(t_remain//60)
            # sec = int(t_remain % 60)
            # print(f'Scanning: {int(progress*100)} %, {min}:{sec:0>2}    ', end='\r')
            # i += 1
            await asyncio.sleep(1)
            # if time() - start > timeout:
                # print('TimeOut')
                # return
        scantime = time()-start
        print(f'{self.__class__.__name__} scan finished\t\t', end='\r\r')
        await asyncio.sleep(1)  # making sure, everything is finished properly
        return scantime

    @property
    def data(self) -> "dict[str,np.ndarray]":
        """
        Contains all scan data of the scan as `dict`.
        Returns `None` if scan has not been finished yet. 
        """
        if not self._uuid:
            return None
        else:
            if not self._data:
                self._data = {}
                for signal in ('M', 'O'):
                    for harmonic in range(0, 5):
                        for ap in ('A', 'P'):
                            channel = signal+str(harmonic)+ap
                            if (data := database.get_data(self.uuid, channel)) is not None:
                                self._data[channel] = data
                for channel in ('EA', 'EP', 'M', 'Z', 'F'):
                    if (data := database.get_data(self.uuid, channel)) is not None:
                        self._data[channel] = data
                for channel, name in self.unique_channels.items():
                    self._data[name] = self._data[channel]

            return self._data

    @staticmethod
    def _as_nea_range(low, high):
        range_ = nea.Range()
        range_.Low, range_.High = low, high
        return range_

    def _remove_duplicates_from_dict(self, params):
        params.pop("self", None)
        params.pop("custom_parameters", None)
        return params

    def overwrite_uuid(self, uuid:str):
        self._uuid = System.Guid(uuid)
        self._events_called = True

def scan_whitelight_customclass(mirror_pos, **params): # scan whitelight

    with WhiteLightScan(mirror_pos=mirror_pos, **params) as wl_scan:
        wl_scan.scan()
        wl_scan.wait_for_scan()
        sleep(0.5)
        data = wl_scan.data

    return data


# In[4]:

def scan_afm(params,counter=-1): # scan whitelight
    print(params)
    with scan.Afm(Name = "AFM"+str(counter), # name displayed in project browser
                      PhysicalOffsetX = params["PhysicalOffsetX"], # central position in x, in um
                      PhysicalOffsetY = params["PhysicalOffsetY"], # central position in y, in um
                      PhysicalSizeX = params["PhysicalSizeX"], # size in x, in um
                      PhysicalSizeY = params["PhysicalSizeY"], # size in y, in um
                      Angle = params["Angle"], # angle of scan, in rad
                      TargetResolutionHeight = params["TargetResolutionHeight"], # number of pixels in x
                      TargetResolutionWidth = params["TargetResolutionWidth"], # number of pixels in y
                      TargetMillisecondsPerPixel = params["TargetMillisecondsPerPixel"]) as afm_scan: # integration time
        afm_scan.scan()
        afm_scan.wait_for_scan()
        sleep(0.3)
        data = afm_scan.data
        return data

def default_params():
    params = {"PhysicalOffsetX":50,
             "PhysicalOffsetY":50,
             "PhysicalSizeX":0.5,
             "PhysicalSizeY":0.5,
             "Angle":0,
             "TargetResolutionHeight":20,
             "TargetResolutionWidth":20,
             "ResolutionDepth":800,
             "TargetMillisecondsPerPixel":9.8,}
    return params

def align_phase_correlation_skimage(image1,image2,params,upsample_factor=100):
    from skimage.registration import phase_cross_correlation

    shift, error, diffphase = phase_cross_correlation(
        image1, image2,
        upsample_factor=upsample_factor
    )
    shift = np.array([shift[1],shift[0]])*np.array([params["PhysicalSizeX"]/params["TargetResolutionWidth"],params["PhysicalSizeY"]/params["TargetResolutionHeight"]])
    
    return shift, error, diffphase

def my_linspace(start, stop, num=50, endpoint=True):
    if num <= 0:
        return []
    if endpoint:
        step = (stop - start) / (num - 1)
    else:
        step = (stop - start) / num
    result = [start + step * i for i in range(num)]
    if endpoint:
        result[-1] = stop
    return result, step

def my_range(start, stop, step, endpoint=True):
    """
    Custom range function to generate a list of numbers.
    """
    if step == 0:
        raise ValueError("Step cannot be zero.")
    if start < stop and step < 0:
        raise ValueError("Step must be positive when start is less than stop.")
    if start > stop and step > 0:
        raise ValueError("Step must be negative when start is greater than stop.")
    if endpoint:
        num = (stop - start) / step + 1
    else:
        num = (stop - start) / step
    result = [start + step * i for i in range(int(num))]
    if endpoint:
        result[-1] = stop
    return result

def run_driftCorrectedStepscan(params,mirror_pos,tappingSetpoint=0.8,mode=align_phase_correlation_skimage,do_ref=False):
    params = deepcopy(params)
    params_ref = deepcopy(params)
    counter = 0
    shifts = []
    errors = []
    start_times = []
    center_positions = [[params["PhysicalOffsetX"],params["PhysicalOffsetY"]]]

    depart_sample()
    approach_sample(tappingSetpoint)
    
    print(f'Measuring initial AFM - This will serve as a reference to shift the stage. If the desired object is not centered then adjust the X,Y coordinates. Otherwise all drift correction will be referenced to a shifted initial position.')
    
    # Update parameters for the first mesurement
    # params["PhysicalRangeM"] = [mirror_pos[0],mirror_pos[0]]
    params["Name"] = "StepScan_WL_"+str(counter)+"_"+f"{round(mirror_pos[0],3):.3f}_um"

    # Params for quick AFM scan for drift correction
    params_ref["Name"] = "StepScan_WL_quickref_"+str(counter)+"_"+f"{round(mirror_pos[0],3):.3f}_um"
    params_ref["TargetResolutionWidth"] = params["TargetResolutionWidth"]//2
    params_ref["TargetResolutionHeight"] = params["TargetResolutionHeight"]//2
    params_ref["TargetMillisecondsPerPixel"] = 3.3

    # Start the first measurement
    if do_ref:
        initial_data = scan_whitelight_customclass(mirror_pos[0], **params_ref)
    else:
        initial_data = scan_whitelight_customclass(mirror_pos[0], **params)

    starting_afm_ref = initial_data[DRIFT_IMAGE]
    new_afm_ref = initial_data[DRIFT_IMAGE]

    print(type(starting_afm_ref), starting_afm_ref.shape)

    # Plot the data for testing
    fig, ax = plt.subplots(1,1)
    ax.set_title(f'Initial AFM drift reference')
    ax.imshow(starting_afm_ref)
    plt.savefig('Initial_AFM_drift_reference.png', dpi=300)
    plt.close()
    
    # Loop through the mirror positions and perform the measurements
    for i in range(len(mirror_pos)):
        counter = counter+1
        new_mirror_pos = mirror_pos[i]
        try:
            # Perform quick AFM scan for drift correction
            if do_ref:
                print(f'Measuring Quick Reference {counter}/{len(mirror_pos)}')
                scan_data_ref = scan_whitelight_customclass(new_mirror_pos, **params_ref)
                new_afm_ref = scan_data_ref[DRIFT_IMAGE]

            # Calculate drift/shifts
            shift, error, _ = mode(starting_afm_ref, new_afm_ref, params_ref)
            shifts.append(shift)
            errors.append(error)
            center_positions.append([center_positions[-1][0]-shift[0],center_positions[-1][1]-shift[1]])

            # Print shift info
            print("Shift after new AFM:", shift)
            print("Alignment Error:", error)

            # Update parameters
            params["PhysicalOffsetX"] = round(center_positions[-1][0], 3)
            params["PhysicalOffsetY"] = round(center_positions[-1][1], 3)
            params["Name"] = "StepScan_WL_"+str(counter)+"_"+f"{round(new_mirror_pos,3):.3f}_um"
            params_ref["PhysicalOffsetX"] = round(center_positions[-1][0], 3)
            params_ref["PhysicalOffsetY"] = round(center_positions[-1][1], 3)
            params_ref["Name"] = "StepScan_WL_quickref_"+str(counter)+"_"+f"{round(new_mirror_pos,3):.3f}_um"

            # Display info
            print(f"\n*** Start New Whitelight at: ", params["PhysicalOffsetX"], params["PhysicalOffsetY"])
            print(f"  Mirror position: ", new_mirror_pos, counter)

            # Perform measurement
            start_times.append(datetime.datetime.now())
            time_estimate = (start_times[-1].timestamp() - start_times[0].timestamp())/(counter+1)*(len(mirror_pos)-counter-1)
            print(f"-> Estimated time remaining: {str(datetime.timedelta(seconds=time_estimate))}")
            main_scan_data = scan_whitelight_customclass(new_mirror_pos, **params)

            if not do_ref:
                new_afm_ref = main_scan_data[DRIFT_IMAGE]

        except Exception as e:
            print(f"Breaking: {e}")
            depart_sample()
            return shifts, center_positions, start_times
        
    depart_sample()
    return shifts, center_positions, start_times
        


# In[ ]:

# Wait for purge time before starting the scan
print(f'Starting the wait for purge for {PURGE_DELAY} minutes')
for k in range(PURGE_DELAY):
    sleep(60)
    print(f"Waited {k+1} minutes / {PURGE_DELAY} minutes")


# # Setting the parameters and START scan

# In[ ]:


params = default_params()
params["PhysicalOffsetX"] = SCANNER_POSITION[0] #µm
params["PhysicalOffsetY"] = SCANNER_POSITION[1] #µm
params["PhysicalSizeX"] = SCAN_AREA[0]
params["PhysicalSizeY"] = SCAN_AREA[1]
params["TargetResolutionWidth"] = PIXEL_AREA[0]
params["TargetResolutionHeight"] = PIXEL_AREA[1]
params["TargetMillisecondsPerPixel"] = INTEGRATION_TIME
params["Angle"] = ROTATION
# params["PhysicalRangeM"] = [0,0]


low = IFG_END_POS
high = IFG_START_POS
numscans = NUM_SCANS

newlow = RESTART_IFG_END_POS
newhigh = RESTART_IFG_START_POS

_, stepsize = my_linspace(high,low,numscans)
positions = my_range(newhigh, newlow, stepsize)
# positions = [705, 703]

time_start = time()
print(f'time start = {datetime.datetime.now()}')
shifts, center_positions, start_times = run_driftCorrectedStepscan(params,positions,mode=align_phase_correlation_skimage)
time_end = time()

print(f'total time in minutes: {(time_end - time_start)/60:.2f} mins')
print(f'total time in hours: {(time_end - time_start)/60/60:.2f} hours\n')


# In[ ]:


handler.disconnect_from_neasnom()

