import asyncio
import logging
import math
import os
import sys
from threading import Event, Thread
from time import monotonic, sleep

import numpy as np

log = logging.getLogger(__name__)


def _import_nea_tools():
    try:
        import nea_tools
    except TypeError as error:
        if "'type' object is not subscriptable" not in str(error):
            raise
        _load_nea_tools_connect_with_postponed_annotations()
        import nea_tools
    return nea_tools


# The modules of nea_tools that connect; the others belong to a connection.
_NEA_TOOLS_CONNECTION_MODULES = ("nea_tools", "nea_tools.utils", "nea_tools.utils.connect")


def _forget_earlier_connection():
    """Unload the nea_tools modules of an earlier connection, so that they are
    imported again for the next one.

    They take the microscope context when they are imported, and subscribe to
    its events (e.g. ScanEnded), so they only ever work with that connection.
    The connecting modules stay: they load .NET, which is possible only once.
    """
    for name in list(sys.modules):
        if not name.startswith("nea_tools.") or name in _NEA_TOOLS_CONNECTION_MODULES:
            continue
        module = sys.modules.pop(name)
        parent, _, attribute = name.rpartition(".")
        # "from nea_tools import database" would find the old module here.
        if vars(sys.modules.get(parent, object)).get(attribute) is module:
            delattr(sys.modules[parent], attribute)


def _load_nea_tools_connect_with_postponed_annotations():
    import __future__
    import importlib.machinery
    import importlib.util
    import site
    import types

    for module_name in list(sys.modules):
        if module_name == "nea_tools" or module_name.startswith("nea_tools."):
            del sys.modules[module_name]

    connect_path = _find_nea_tools_connect_path(site)
    loader = importlib.machinery.SourceFileLoader(
        "nea_tools.utils.connect", connect_path
    )
    spec = importlib.util.spec_from_loader(
        "nea_tools.utils.connect", loader, origin=connect_path
    )
    module = types.ModuleType("nea_tools.utils.connect")
    module.__file__ = connect_path
    module.__loader__ = loader
    module.__package__ = "nea_tools.utils"
    module.__spec__ = spec

    with open(connect_path, encoding="utf-8") as source_file:
        source = source_file.read()
    code = compile(
        source, connect_path, "exec",
        flags=__future__.annotations.compiler_flag,
        dont_inherit=True,
    )
    sys.modules["nea_tools.utils.connect"] = module
    exec(code, module.__dict__)


def _find_nea_tools_connect_path(site_module):
    search_roots = []
    try:
        search_roots.extend(site_module.getsitepackages())
    except AttributeError:
        pass
    try:
        search_roots.append(site_module.getusersitepackages())
    except AttributeError:
        pass
    search_roots.extend(sys.path)

    for root in search_roots:
        if not root:
            continue
        candidate = os.path.join(root, "nea_tools", "utils", "connect.py")
        if os.path.isfile(candidate):
            return candidate
    raise ModuleNotFoundError("Could not find nea_tools.utils.connect")

def _as_seconds(value):
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


# Travel of the interferometer mirror (um): every mirror position, and both
# ends of an interferometer range, lie within it.
MIRROR_POSITION_MIN = 0.0
MIRROR_POSITION_MAX = 800.0


def interferometer_range(center, distance):
    """(low, high) mirror positions (um) of an interferogram of `distance`
    um around `center`: center -/+ distance / 2, each kept within
    MIRROR_POSITION_MIN..MIRROR_POSITION_MAX."""
    center, distance = float(center), float(distance)
    if not math.isfinite(center) or not math.isfinite(distance) or distance < 0:
        raise ValueError(f"Invalid interferometer range: center {center}, distance {distance}.")

    def clamp(value):
        return min(max(value, MIRROR_POSITION_MIN), MIRROR_POSITION_MAX)

    return clamp(center - distance / 2.0), clamp(center + distance / 2.0)


TIP_APPROACHING = "approaching"
TIP_IN_CONTACT = "contact"
TIP_RETRACTED = "retracted"


def read_tip_state(context):
    """The tip state: approaching, in contact with the sample, or neither,
    i.e. retracted / sample departed.

    The tip is only in contact while the Z regulator is on. The microscope
    tells every connected program when that changes. The SDK's contact flag
    alone is not enough: it stays set when another program (neaSCAN)
    retracts the tip, and it can be missed when connecting in contact.
    """
    logic, microscope = context.Logic, context.Microscope
    if logic.IsApproachingSample:
        return TIP_APPROACHING
    if not microscope.IsRegulatorOutputEnabled:
        return TIP_RETRACTED
    if logic.IsInContactWithSample or microscope.IsRegulatorSetpointReachedZ:
        return TIP_IN_CONTACT
    # The regulator is on, but has not reached the sample yet.
    return TIP_APPROACHING


def read_tip_position(context):
    """(x, y) of the tip on the sample in um, in the coordinates of the scans.

    The microscope reports it continuously, also when another program
    (neaSCAN) moves the tip, so reading it asks nothing of the instrument.
    """
    position = context.Microscope.TipPhysicalPosition
    return float(position.X), float(position.Y)


# Lateral tip speed in um per ms, the default of the SDK: 1 um/s.
TIP_MOVE_SPEED = 0.001


def move_tip(x, y, speed=TIP_MOVE_SPEED):
    """Start moving the tip to (x, y) in um, in the coordinates of the scans,
    and return while it moves (TipPositionMonitor follows it).

    The instrument decides whether it can move now: the SDK raises an
    IncorrectStateError if not, e.g. during a scan.
    """
    x, y = float(x), float(y)
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Tip position coordinates must be finite.")
    # Only importable once connected.
    from nea_tools.logic.move_tip_position import MoveTipPosition

    MoveTipPosition(x, y, speed)


class _TipMonitor:
    """Reads a value in a background thread every `interval` s while connected.

    `callback` is called with the first value read and then whenever it
    changes. Errors while reading, e.g. during disconnect, are ignored and
    keep the last value, so monitoring never disturbs the instrument.
    Subclasses give the reading in poll().
    """

    def __init__(self, context, callback, interval):
        self._context = context
        self._callback = callback
        self._interval = interval
        self._stop = Event()
        self._thread = None

    def start(self):
        if self._thread is not None:
            return self
        self._stop.clear()
        self._thread = Thread(target=self._run, name=type(self).__name__, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def poll(self):
        """Read once, report a change and return the value."""
        raise NotImplementedError

    def _run(self):
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(self._interval)


class TipStateMonitor(_TipMonitor):
    """Follows the tip state: callback(state) with TIP_APPROACHING,
    TIP_IN_CONTACT or TIP_RETRACTED."""

    def __init__(self, context, callback, interval=0.5):
        super().__init__(context, callback, interval)
        self.state = None

    def poll(self):
        try:
            state = read_tip_state(self._context)
        except Exception:
            return self.state
        if state != self.state:
            self.state = state
            self._callback(state)
        return state


class TipPositionMonitor(_TipMonitor):
    """Follows the tip position: callback(x, y) in um."""

    def __init__(self, context, callback, interval=0.1):
        super().__init__(context, callback, interval)
        self.position = None

    def poll(self):
        try:
            position = read_tip_position(self._context)
        except Exception:
            return self.position
        if position != self.position and all(map(math.isfinite, position)):
            self.position = position
            self._callback(*position)
        return self.position


# The channels of a white-light image shown while it is measured, in the order
# in which the finished image lists them.
IMAGE_CHANNELS = tuple(
    f"{signal}{harmonic}{part}" for signal in "MO" for harmonic in range(5) for part in "AP"
) + ("Z",)


class LiveImageMonitor:
    """Reports the image of a running white-light scan while it is measured,
    from a background thread.

    `callback(channels)` gets {"O2A": 2D array, ...} of the whole image every
    `interval` s if pixels were added; those not measured yet are NaN. The
    data is that of neaSCAN's own live preview, which fetches the new pixels
    of the channels that are observed: those of IMAGE_CHANNELS while the scan
    runs.

    Enter it before the scan starts, so that the scan shown before is not
    mistaken for it. An error ends the live image only: it is informative and
    must never disturb the scan.
    """

    def __init__(self, context, callback, interval=0.5):
        self._context = context
        self._callback = callback
        self._interval = interval
        self._stop = Event()
        self._thread = None
        self._previous_scan = None
        self._observed = []
        # (scan, received pixels of every channel) of the last report.
        self._reported = None

    def __enter__(self):
        try:
            self._previous_scan = self._scan_id()
        except Exception:
            self._give_up()
            return self
        self._thread = Thread(target=self._run, name="LiveImageMonitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return False

    @staticmethod
    def _give_up():
        # Called in an except block: the traceback is that of the error.
        log.warning("The live image is not available", exc_info=True)

    def _scan_id(self):
        """Id of the scan in the live preview, or None."""
        parameters = self._context.Microscope.Preview.ScanParameters
        return None if parameters is None else str(parameters.Uuid)

    @staticmethod
    def _on_pixels_changed(*_args):
        """Its subscription alone makes neaSCAN fetch a channel."""

    def _pixels(self, name):
        import Nea.Client.SharedDefinitions as nea

        return self._context.Microscope.Preview.get_Item(nea.Channel.FromString(name))

    def _received(self):
        """{channel name: its pixels} of the channels that have data. Observes
        those not observed yet."""
        received = {}
        for name in IMAGE_CHANNELS:
            pixels = self._pixels(name)
            if pixels is None:
                continue
            if not pixels.IsObserved:
                pixels.CollectionRangeChanged += self._on_pixels_changed
                self._observed.append(pixels)
            if int(pixels.RawLoadedCount) > 0:
                received[name] = pixels
        return received

    def _stop_observing(self):
        observed, self._observed = self._observed, []
        for pixels in observed:
            try:
                pixels.CollectionRangeChanged -= self._on_pixels_changed
            except Exception:
                log.debug("Could not stop observing the live image", exc_info=True)

    @staticmethod
    def _image(pixels):
        from nea_tools.utils.array_converter import as_numpy_array, observable_pixels_as_singles_array

        size = pixels.Resolution
        values = as_numpy_array(observable_pixels_as_singles_array(pixels))
        return values.reshape(int(size.Height), int(size.Width))

    def read(self):
        """The image so far, or None if nothing was added since the last."""
        scan = self._scan_id()
        if scan is None or scan == self._previous_scan:
            return None
        received = self._received()
        state = scan, {name: int(pixels.RawLoadedCount) for name, pixels in received.items()}
        if not received or state == self._reported:
            return None
        images = {name: self._image(pixels) for name, pixels in received.items()}
        self._reported = state
        return images

    def _run(self):
        pause = self._interval
        try:
            while not self._stop.wait(pause):
                started = monotonic()
                images = self.read()
                if images is not None and not self._stop.is_set():
                    self._callback(images)
                # Large images take longer to read: leave time for the scan.
                pause = max(self._interval, 5.0 * (monotonic() - started))
        except Exception:
            self._give_up()
        finally:
            self._stop_observing()


def partial_image(channels, fraction):
    """The first `fraction` (0..1) of the pixels of an image, the others NaN:
    what LiveImageMonitor reports, for simulated scans."""
    result = {}
    for name, values in channels.items():
        image = np.array(values, dtype=float)
        measured = int(min(max(float(fraction), 0.0), 1.0) * image.size)
        image.reshape(-1)[measured:] = np.nan
        result[name] = image
    return result


class ScanProgressMonitor:
    """Report the progress of a running scan from a background thread.

    While the scan runs, `callback(fraction, remaining_seconds)` is called
    every `interval` seconds. The fraction is the SDK's route progress
    (context.Microscope.Py.RouteProgress, 0..1). The remaining time comes
    from the scan's expected duration, or, when that is unknown, is
    extrapolated from the time spent so far (None until progress starts).
    Nothing is reported until the scan reports that it is scanning, so a
    progress value left over from an earlier scan is not shown. Errors while
    reading progress are ignored: progress is informative and must never
    disturb the scan.

    Use it around the wait for the scan:

        with ScanProgressMonitor(measurement, context, callback):
            measurement.wait_for_scan()
    """

    def __init__(self, measurement, context, callback, interval=0.5):
        self._measurement = measurement
        self._context = context
        self._callback = callback
        self._interval = interval
        self._stop = Event()
        self._thread = None
        self._scan_started = None

    def __enter__(self):
        self._stop.clear()
        self._thread = Thread(target=self._run, name="ScanProgressMonitor", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return False

    def _duration(self):
        duration = _as_seconds(getattr(self._measurement, "duration", None))
        if duration is not None:
            return duration
        try:
            return _as_seconds(self._measurement.scanparameters.Duration.TotalSeconds)
        except Exception:
            return None

    def _is_scanning(self):
        try:
            return bool(self._measurement.is_scanning)
        except Exception:
            return True

    def read(self):
        """(fraction, remaining seconds or None), or None while not scanning."""
        if not self._is_scanning():
            return None
        now = monotonic()
        if self._scan_started is None:
            self._scan_started = now
        fraction = float(self._context.Microscope.Py.RouteProgress)
        if not math.isfinite(fraction):
            return None
        fraction = min(max(fraction, 0.0), 1.0)
        duration = self._duration()
        if duration is not None:
            remaining = (1.0 - fraction) * duration
        elif fraction > 0:
            remaining = (now - self._scan_started) * (1.0 - fraction) / fraction
        else:
            remaining = None
        return fraction, remaining

    def _run(self):
        while not self._stop.wait(self._interval):
            try:
                progress = self.read()
            except Exception:
                continue
            if progress is not None:
                self._callback(*progress)


class neaSNOM():
    def __init__(self, path_to_dll, fingerprint, host="nea-server"):
        self.name = None
        self.connected = False
        self.context = None
        self.nea = None
        self.path_to_dll = path_to_dll
        self.fingerprint = fingerprint
        self.host = host
        self.approach_sample = None
        self.depart_sample = None
        self.scan = None
        self._nea_tools = None

    def connect_to_sensor(self, path_to_dll=None, fingerprint=None, host=None):
        if self.connected:
            raise RuntimeError("Instrument is already connected.")
        neaspec = sys.modules.get("neaspec")
        if neaspec is not None and getattr(neaspec, "context", None) is not None:
            raise ConnectionError("An SDK connection is already active in this process.")
        if path_to_dll is not None:
            self.path_to_dll = path_to_dll
        if fingerprint is not None:
            self.fingerprint = fingerprint
        if host is not None:
            self.host = host

        import nest_asyncio

        nea_tools = _import_nea_tools()
        _forget_earlier_connection()
        owns_loop = False
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            owns_loop = True
        try:
            nest_asyncio.apply(loop)
            context = loop.run_until_complete(
                nea_tools.connect(self.host, self.fingerprint, self.path_to_dll)
            )
        finally:
            if owns_loop:
                asyncio.set_event_loop(None)
                loop.close()

        try:
            if context is None:
                raise ConnectionError("The SDK did not return a microscope context.")
            import Nea.Client.SharedDefinitions as nea
            from nea_tools.logic import approach_sample, depart_sample, scan
        except Exception:
            nea_tools.disconnect()
            raise

        self.context = context
        self.nea = nea
        self.approach_sample = approach_sample
        self.depart_sample = depart_sample
        self.scan = scan
        self._nea_tools = nea_tools
        self.connected = True
        log.info("Connected to the microscope")
        return True

    def close(self):
        """Disconnect. The tip stays where it is: neaSCAN is not told when
        another program retracts it, and would go on showing contact."""
        if self.connected:
            log.info("Disconnecting from the microscope")
            self._nea_tools.disconnect()
            self.connected = False
            self.context = None
            self.nea = None
            self.approach_sample = None
            self.depart_sample = None
            self.scan = None
            self._nea_tools = None
        else:
            log.info("Disconnect: the microscope was not connected")

    def scan_whitelight_customclass(self,mirror_pos, **params): # scan whitelight

        with CustomWhiteLightScan(self,mirror_pos=mirror_pos, **params) as wl_scan:
            wl_scan.scan()
            wl_scan.wait_for_scan()
            sleep(0.5)
            data = wl_scan.data

        return data

class CustomWhiteLightScan:
    '''Provides general methods for starting, pausing and cancelling Scans.
    Custom Parameters can be added to specify the scan. Otherwise default values 
    will be used.
    '''

    @property
    def unique_channels(self) -> "dict[str,str]":
        """Mapping of special channel names channel_name : displayed_name"""
        from nea_tools.datatypes.scanparameters import get_channel_translations

        return get_channel_translations(self.scanmode)

    @property
    def uuid(self):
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
    @property
    def microscope(self):
        return self._microscope

    # @_is_sdk_supported
    def __init__(self, microscope, mirror_pos = 0, **custom_parameters):
        # creating new parameters from default
        
        self._microscope = microscope

        self._scanparameters = self._microscope.context.Logic.DefaultScanParameters.Spawn()
        # The defaults name a light source of an earlier scan, and the SDK
        # would switch to it. Without one, the scan leaves the source that is
        # active in neaSCAN as it is.
        self._scanparameters.LaserSource = None

        self._scanmode = "Whitelight"
        self._scanparameters.ScanMode = self._microscope.nea.ScanMode.Whitelight
        self._scanparameters.PhysicalRangeM = self._microscope.nea.Range()
        self._scanparameters.PhysicalRangeM.Low = mirror_pos
        self._scanparameters.PhysicalRangeM.High = mirror_pos
        self.set_custom_parameters(**custom_parameters)

        self.duration = self.scanparameters.Duration.TotalSeconds
        self._is_completed = False
        self._events_called = False
        self._uuid = None
        self._data = None
        self._pixel_position = None
        self._scan_ended = Event()

    def __enter__(self):
        # logging.debug(f'subscribing events {self.events}') #only debug reason
        context = self._microscope.context
        context.Logic.ScanStarted += self._on_scan_started
        context.Logic.ScanEnded += self._on_scan_ended
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        # if self.is_scanning:
        #     self.cancel_scan()
        context = self._microscope.context
        context.Logic.ScanStarted -= self._on_scan_started
        context.Logic.ScanEnded -= self._on_scan_ended
        if exception_type is KeyboardInterrupt:
            context.Microscope.Cancel.Execute()

    def set_custom_parameters(self, **custom_parameters):
        """Writes custom_parameters to underlying scanparamters"""
        for key, value in custom_parameters.items():
            setter = getattr(self._scanparameters, f'set_{key}')
            setter(value)

    # tasks
    def pause_scan(self):
        """Suspend scanning"""
        if not self._microscope.context.Logic.PauseScan.CanExecute():
            from nea_tools.utils.exceptions import IncorrectStateError

            raise IncorrectStateError("PauseScan",None,self._microscope.context.Logic.CurrentState)
        self._microscope.context.Logic.PauseScan.Execute()

    def continue_scan(self):
        """Start scan after pausing"""
        if not self._microscope.context.Logic.ContinueScan.CanExecute():
            from nea_tools.utils.exceptions import IncorrectStateError

            raise IncorrectStateError("ContinueScan",None,self._microscope.context.Logic.CurrentState)
        self._microscope.context.Logic.ContinueScan.Execute()

    def cancel_scan(self):
        """Abort Scan"""
        if not self._microscope.context.Logic.CancelScan.CanExecute():
            from nea_tools.utils.exceptions import IncorrectStateError

            raise IncorrectStateError("CancelScan",None,self._microscope.context.Logic.CurrentState)
        self._microscope.context.Logic.CancelScan.Execute()

    def scan(self):
        """Runs scan using defined or default ScanParameters"""
        logic = self._microscope.context.Logic
        if not logic.Scan.CanExecute(self.scanparameters):
            from nea_tools.utils.exceptions import IncorrectStateError

            raise IncorrectStateError("Scan", self.scanparameters, logic.CurrentState)
        self._uuid = None
        self._data = None
        self._is_completed = False
        self._events_called = False
        self._pixel_position = None
        self._scan_ended.clear()
        logic.Scan.Execute(self.scanparameters)

    # Verification Bools
    @property
    def is_prescanning(self):
        '''Shows if prescan was started, no matter if paused or not.'''
        return self._microscope.context.Logic.get_IsPreScanning()

    @property
    def is_scanning(self):
        '''Shows if scan procedure (setting lasers, prescan and scan) is running.'''
        return self._microscope.context.Logic.get_IsScanning()

    @property
    def is_scan_in_progress(self):
        '''Shows if a scan was started, no matter if paused or not.'''
        return self._microscope.context.Logic.get_IsScanInProgress()

    @property
    def is_pausing_scan(self):
        """Determines whether scan is suspended"""
        return self._microscope.context.Logic.get_IsPausingScan()

    # OnEvents
    def _on_scan_started(self, sender, args):
        """Will be called when scan is started"""
        log.info("%s started", self.__class__.__name__)
        self._progress_logged = -1
        self._is_completed = False
        self._events_called = True

    def _on_scan_ended(self, sender, args):
        """Will be called when scan finishes"""
        log.info(
            "%s ended (completed: %s), scan id %s",
            self.__class__.__name__, args.IsCompleted, args.ScanParameters.Uuid,
        )
        self._uuid = args.ScanParameters.Uuid
        self._data = None
        self._is_completed = args.IsCompleted
        self._pixel_position = args.PixelPosition
        self._scanparameters = args.ScanParameters
        self._events_called = True
        self._scan_ended.set()

    def wait_for_scan(self, timeout: float = None) -> float:
        """
        Wait for the scan-end event and return the elapsed time in seconds.
        A positive timeout raises TimeoutError; 0 or None waits indefinitely.
        """
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must not be negative")
        start = monotonic()
        while True:
            remaining = timeout - (monotonic() - start) if timeout else None
            if remaining is not None and remaining <= 0:
                raise TimeoutError("Timed out waiting for the scan to end; the scan may still be running.")
            if self._scan_ended.wait(min(1.0, remaining) if remaining is not None else 1.0):
                break
            if timeout and monotonic() - start >= timeout:
                raise TimeoutError("Timed out waiting for the scan to end; the scan may still be running.")
            if self.is_scanning:
                self._print_progress()
        scantime = monotonic() - start
        print(f'{self.__class__.__name__} scan finished\t\t', end='\r')
        log.debug("%s finished after %.1f s", self.__class__.__name__, scantime)
        sleep(0.5)  # making sure, everything is finished properly
        return scantime

    async def await_async(self, timeout=None):
        if timeout is not None and timeout < 0:
            raise ValueError("timeout must not be negative")
        start = monotonic()
        while not self._scan_ended.is_set():
            remaining = timeout - (monotonic() - start) if timeout else None
            if remaining is not None and remaining <= 0:
                raise TimeoutError("Timed out waiting for the scan to end; the scan may still be running.")
            await asyncio.sleep(min(1.0, remaining) if remaining is not None else 1.0)
            if timeout and not self._scan_ended.is_set() and monotonic() - start >= timeout:
                raise TimeoutError("Timed out waiting for the scan to end; the scan may still be running.")
            if not self._scan_ended.is_set() and self.is_scanning:
                self._print_progress()
        scantime = monotonic() - start
        print(f'{self.__class__.__name__} scan finished\t\t', end='\r')
        log.debug("%s finished after %.1f s", self.__class__.__name__, scantime)
        await asyncio.sleep(1)  # making sure, everything is finished properly
        return scantime

    def _print_progress(self):
        progress = self._microscope.context.Microscope.Py.RouteProgress
        remaining = int((1 - progress) * self.duration)
        # The console shows every update on one line; the log every 10 %.
        tenth = int(progress * 10)
        if tenth > getattr(self, "_progress_logged", -1):
            self._progress_logged = tenth
            log.debug(
                "%s %d %%, %d:%02d left", self.__class__.__name__,
                int(progress * 100), remaining // 60, remaining % 60,
            )
        print(f'Scanning: {int(progress * 100)} %, {remaining // 60}:{remaining % 60:02}    ', end='\r')

    @property
    def data(self) -> "dict[str,np.ndarray]":
        """
        Contains all scan data of the scan as `dict`.
        Returns `None` if scan has not been finished yet. 
        """
        scan_uuid = self.uuid
        if not scan_uuid:
            return None
        cached = self._data
        if cached is not None and cached[0] == scan_uuid:
            return cached[1]

        from nea_tools import database

        channels = {}
        for signal in ('M', 'O'):
            for harmonic in range(0, 5):
                for ap in ('A', 'P'):
                    channel = signal+str(harmonic)+ap
                    if (data := database.get_data(scan_uuid, channel)) is not None:
                        channels[channel] = data
        for channel in ('EA', 'EP', 'M', 'Z', 'F'):
            if (data := database.get_data(scan_uuid, channel)) is not None:
                channels[channel] = data
        for channel, name in self.unique_channels.items():
            if channel in channels:
                channels[name] = channels[channel]

        if self.uuid != scan_uuid:
            raise RuntimeError("Scan changed while its data was being loaded; retry the read.")
        if channels:
            self._data = (scan_uuid, channels)
        return channels


    def _as_nea_range(self, low, high):
        range_ = self._microscope.nea.Range()
        range_.Low, range_.High = low, high
        return range_

    def _remove_duplicates_from_dict(self, params):
        params.pop("self", None)
        params.pop("custom_parameters", None)
        return params

    def overwrite_uuid(self, uuid:str):
        from System import Guid

        self._uuid = Guid(uuid)
        self._data = None
        self._events_called = True