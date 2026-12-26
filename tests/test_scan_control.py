import asyncio
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scan_control import (
    CustomWhiteLightScan, LiveImageMonitor, ScanProgressMonitor, TipPositionMonitor, TipStateMonitor, interferometer_range, move_tip, partial_image, neaSNOM,
    read_tip_state,
)
from step_scan_app import InstrumentConnectionWorker, InstrumentDisconnectWorker


class NeaSnomConnectionTests(unittest.TestCase):
    def test_module_import_does_not_load_sdk(self):
        project_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                (
                    "import sys; import scan_control; "
                    "assert not any(name == 'nea_tools' or name.startswith("
                    "'nea_tools.') or name == 'neaspec' or name == 'Nea' "
                    "or name.startswith('Nea.') for name in sys.modules)"
                ),
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_connect_in_worker_thread_then_disconnect_without_departure(self):
        context = SimpleNamespace(Logic=object())
        sdk = ModuleType("nea_tools")
        sdk.__path__ = []
        sdk.disconnect = Mock()
        approach, depart = Mock(), Mock()
        shared = ModuleType("Nea.Client.SharedDefinitions")
        logic = ModuleType("nea_tools.logic")
        logic.approach_sample = approach
        logic.depart_sample = depart
        logic.scan = object()
        connect_args = []

        async def connect(*args):
            connect_args.append(args)
            nea = ModuleType("Nea")
            nea.__path__ = []
            client = ModuleType("Nea.Client")
            client.__path__ = []
            nea.Client = client
            client.SharedDefinitions = shared
            sys.modules.update({
                "Nea": nea,
                "Nea.Client": client,
                "Nea.Client.SharedDefinitions": shared,
                "nea_tools.logic": logic,
            })
            return context

        sdk.connect = connect
        nest = SimpleNamespace(apply=Mock())
        microscope = neaSNOM("dll-dir", "fingerprint", "custom-host")
        errors = []

        def run():
            try:
                microscope.connect_to_sensor()
            except Exception as error:
                errors.append(error)

        with patch.dict(sys.modules, {"nea_tools": sdk, "nest_asyncio": nest}):
            with patch("scan_control._import_nea_tools", return_value=sdk):
                thread = threading.Thread(target=run)
                thread.start()
                thread.join()
                self.assertEqual(errors, [])
                self.assertTrue(microscope.connected)
                self.assertIs(microscope.context, context)
                self.assertIs(microscope.nea, shared)
                self.assertIs(microscope.approach_sample, approach)
                self.assertIs(microscope.scan, logic.scan)
                self.assertEqual(connect_args, [("custom-host", "fingerprint", "dll-dir")])
                microscope.close()

        depart.assert_not_called()
        sdk.disconnect.assert_called_once_with()
        self.assertFalse(microscope.connected)
        self.assertIsNone(microscope.context)

    def test_missing_context_or_sdk_import_cleans_up(self):
        for context in (None, SimpleNamespace(Logic=object())):
            with self.subTest(context=context):
                sdk = SimpleNamespace(disconnect=Mock())

                async def connect(*args):
                    return context

                sdk.connect = connect
                loop = asyncio.new_event_loop()
                microscope = neaSNOM("dll", "fingerprint")
                with patch.dict(sys.modules, {"nest_asyncio": SimpleNamespace(apply=Mock())}):
                    with patch("scan_control._import_nea_tools", return_value=sdk):
                        with patch("scan_control.asyncio.get_event_loop", return_value=loop):
                            try:
                                with self.assertRaises((ConnectionError, ModuleNotFoundError)):
                                    microscope.connect_to_sensor()
                            finally:
                                loop.close()
                sdk.disconnect.assert_called_once_with()
                self.assertFalse(microscope.connected)

    def test_existing_connection_is_not_replaced(self):
        microscope = neaSNOM("dll", "fingerprint")
        with patch.dict(sys.modules, {"neaspec": SimpleNamespace(context=object())}):
            with self.assertRaisesRegex(ConnectionError, "already active"):
                microscope.connect_to_sensor()

    def test_reconnecting_imports_the_sdk_for_the_new_connection(self):
        """A stand-in for nea_tools whose modules take the context when they
        are imported, like the real ones."""
        files = {
            "__init__.py": "",
            "utils/__init__.py": "",
            "utils/connect.py": "loads = []",
            "utils/events.py": "from neaspec import context\ncontext.subscribers.append(__name__)",
            "database.py": "from neaspec import context",
            "logic/__init__.py": "from . import scan\nfrom .approach import approach_sample, depart_sample",
            "logic/scan.py": "from neaspec import context\nfrom ..utils import events",
            "logic/approach.py": "from neaspec import context\n"
                                 "def approach_sample(): return context\n"
                                 "def depart_sample(): return context",
        }
        nea, client = ModuleType("Nea"), ModuleType("Nea.Client")
        nea.Client, client.SharedDefinitions = client, ModuleType("Nea.Client.SharedDefinitions")
        real_sdk = {name for name in sys.modules if name.split(".")[0] == "nea_tools"}
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {
            "Nea": nea, "Nea.Client": client,
            "Nea.Client.SharedDefinitions": client.SharedDefinitions,
            "nest_asyncio": SimpleNamespace(apply=Mock()),
        }), patch.object(sys, "path", [folder, *sys.path]):
            for name in real_sdk:
                del sys.modules[name]
            for name, source in files.items():
                path = Path(folder, "nea_tools", name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
            import nea_tools
            import nea_tools.utils.connect as connecting

            async def connect(*_args):
                context = SimpleNamespace(subscribers=[])
                sys.modules["neaspec"] = SimpleNamespace(context=context)
                return context

            nea_tools.connect = connect
            nea_tools.disconnect = lambda: sys.modules.update(neaspec=SimpleNamespace(context=None))
            microscope, contexts = neaSNOM("dll", "fingerprint"), []
            for _ in range(3):
                microscope.connect_to_sensor()
                from nea_tools import database

                context = microscope.context
                contexts.append(context)
                self.assertIs(database.context, context)
                self.assertIs(microscope.scan.context, context)
                self.assertIs(microscope.approach_sample(), context)
                # The SDK listens to the events of the new connection.
                self.assertEqual(context.subscribers, ["nea_tools.utils.events"])
                microscope.close()
            self.assertEqual(len({id(context) for context in contexts}), 3)
            # .NET can be loaded only once.
            self.assertIs(sys.modules["nea_tools.utils.connect"], connecting)

    def test_connection_worker_uses_microscope_wrapper(self):
        microscope = SimpleNamespace(
            connect_to_sensor=Mock(),
            context=object(),
            nea=object(),
            approach_sample=Mock(),
            depart_sample=Mock(),
        )
        worker = InstrumentConnectionWorker("host", "fingerprint", "dll")
        results, errors = [], []
        worker.connected.connect(lambda *args: results.append(args))
        worker.failed.connect(errors.append)
        with patch("step_scan_app.neaSNOM", return_value=microscope) as factory:
            worker.run()
        factory.assert_called_once_with("dll", "fingerprint", "host")
        microscope.connect_to_sensor.assert_called_once_with()
        self.assertEqual(errors, [])
        self.assertEqual(
            results,
            [(microscope, microscope.context, microscope.nea,
              microscope.approach_sample, microscope.depart_sample)],
        )

    def _disconnect(self, close):
        microscope = SimpleNamespace(close=close, depart_sample=Mock())
        worker = InstrumentDisconnectWorker(microscope)
        errors, disconnected = [], []
        worker.failed.connect(errors.append)
        worker.disconnected.connect(lambda: disconnected.append(True))
        worker.run()
        close.assert_called_once_with()
        microscope.depart_sample.assert_not_called()
        return errors, disconnected

    def test_disconnect_worker_leaves_the_tip(self):
        self.assertEqual(self._disconnect(Mock()), ([], [True]))

    def test_disconnect_worker_reports_an_error(self):
        errors, disconnected = self._disconnect(Mock(side_effect=RuntimeError("no answer")))
        self.assertEqual((errors, disconnected), (["no answer"], []))

    def test_custom_scan_unsubscribes_and_cancels_on_keyboard_interrupt(self):
        class Event:
            def __init__(self):
                self.handlers = []

            def __iadd__(self, handler):
                self.handlers.append(handler)
                return self

            def __isub__(self, handler):
                self.handlers.remove(handler)
                return self

        started, ended = Event(), Event()
        cancel = Mock()
        context = SimpleNamespace(
            Logic=SimpleNamespace(ScanStarted=started, ScanEnded=ended),
            Microscope=SimpleNamespace(Cancel=SimpleNamespace(Execute=cancel)),
        )
        scan = CustomWhiteLightScan.__new__(CustomWhiteLightScan)
        scan._microscope = SimpleNamespace(context=context)
        with self.assertRaises(KeyboardInterrupt):
            with scan:
                self.assertEqual(len(started.handlers), 1)
                self.assertEqual(len(ended.handlers), 1)
                raise KeyboardInterrupt
        self.assertEqual(started.handlers, [])
        self.assertEqual(ended.handlers, [])
        cancel.assert_called_once_with()


class CustomWhiteLightScanTests(unittest.TestCase):
    def setUp(self):
        self.scan = CustomWhiteLightScan.__new__(CustomWhiteLightScan)
        self.scan._scanmode = "Whitelight"
        self.scan._uuid = "first"
        self.scan._data = None
        self.scan._scan_ended = threading.Event()
        # Asked for if a wait ends just before its timeout.
        self.scan._microscope = SimpleNamespace(context=SimpleNamespace(
            Logic=SimpleNamespace(get_IsScanning=lambda: False)
        ))

    def test_wavelength_is_set_on_scan_parameters(self):
        params = SimpleNamespace(
            Duration=SimpleNamespace(TotalSeconds=1),
            set_LaserSourceTargetWavelength=Mock(),
        )
        microscope = SimpleNamespace(
            context=SimpleNamespace(Logic=SimpleNamespace(
                DefaultScanParameters=SimpleNamespace(Spawn=lambda: params)
            )),
            nea=SimpleNamespace(
                ScanMode=SimpleNamespace(Whitelight="Whitelight"),
                Range=SimpleNamespace,
            ),
        )
        # The source of an earlier scan, as the SDK's defaults have it.
        params.LaserSource = "Synchrotron A"
        CustomWhiteLightScan(microscope, mirror_pos=12, LaserSourceTargetWavelength=1.5)
        params.set_LaserSourceTargetWavelength.assert_called_once_with(1.5)
        # No source: the SDK keeps the one active in neaSCAN.
        self.assertIsNone(params.LaserSource)
        self.assertEqual((params.PhysicalRangeM.Low, params.PhysicalRangeM.High), (12, 12))

    def test_data_skips_missing_translations_and_retries_failed_reads(self):
        get_data = Mock(side_effect=[object(), RuntimeError("database failure")])
        sdk = SimpleNamespace(database=SimpleNamespace(get_data=get_data))
        with patch.dict(sys.modules, {"nea_tools": sdk}):
            with patch.object(
                CustomWhiteLightScan, "unique_channels",
                new_callable=lambda: property(lambda self: {"M0A": "amplitude", "M1A": "missing"}),
            ):
                with self.assertRaisesRegex(RuntimeError, "database failure"):
                    _ = self.scan.data
                self.assertIsNone(self.scan._data)

                amplitude = object()
                get_data.side_effect = lambda uuid, channel: amplitude if channel == "M0A" else None
                data = self.scan.data
                self.assertEqual(data, {"M0A": amplitude, "amplitude": amplitude})
                previous_calls = get_data.call_count
                self.assertIs(self.scan.data, data)
                self.assertEqual(get_data.call_count, previous_calls)

    def test_empty_data_is_retried(self):
        get_data = Mock(return_value=None)
        sdk = SimpleNamespace(database=SimpleNamespace(get_data=get_data))
        with patch.dict(sys.modules, {"nea_tools": sdk}):
            with patch.object(
                CustomWhiteLightScan, "unique_channels",
                new_callable=lambda: property(lambda self: {}),
            ):
                self.assertEqual(self.scan.data, {})
                previous_calls = get_data.call_count
                self.assertEqual(self.scan.data, {})
                self.assertGreater(get_data.call_count, previous_calls)

    def test_scan_change_during_read_does_not_cache_mixed_data(self):
        def get_data(uuid, channel):
            if channel == "M0A":
                self.scan._on_scan_ended(
                    None,
                    SimpleNamespace(
                        ScanParameters=SimpleNamespace(Uuid="next"),
                        IsCompleted=True,
                        PixelPosition=1,
                    ),
                )
                return object()
            return None

        get_data = Mock(side_effect=get_data)
        sdk = SimpleNamespace(database=SimpleNamespace(get_data=get_data))
        with patch.dict(sys.modules, {"nea_tools": sdk}):
            with patch.object(
                CustomWhiteLightScan, "unique_channels",
                new_callable=lambda: property(lambda self: {}),
            ):
                with self.assertRaisesRegex(RuntimeError, "Scan changed"):
                    _ = self.scan.data
        self.assertTrue(all(call.args[0] == "first" for call in get_data.call_args_list))
        self.assertIsNone(self.scan._data)

    def test_new_scan_and_uuid_clear_cached_data(self):
        execute = Mock()
        self.scan._microscope = SimpleNamespace(
            context=SimpleNamespace(Logic=SimpleNamespace(
                Scan=SimpleNamespace(Execute=execute, CanExecute=Mock(return_value=True))
            ))
        )
        self.scan._scanparameters = object()
        self.scan._data = {"Z": object()}
        self.scan._is_completed = True
        self.scan._events_called = True
        self.scan._pixel_position = object()
        self.scan.scan()
        execute.assert_called_once_with(self.scan.scanparameters)
        self.assertIsNone(self.scan.uuid)
        self.assertIsNone(self.scan.data)
        self.assertFalse(self.scan.is_completed)
        self.assertFalse(self.scan._events_called)
        self.assertIsNone(self.scan.pixel_position)

        self.scan._data = {"Z": object()}
        with patch.dict(sys.modules, {"System": SimpleNamespace(Guid=lambda uuid: uuid)}):
            self.scan.overwrite_uuid("second")
        self.assertEqual(self.scan.uuid, "second")
        self.assertIsNone(self.scan._data)

    def test_scan_end_invalidates_cached_data(self):
        self.scan._data = {"Z": object()}
        parameters = SimpleNamespace(Uuid="next")
        self.scan._on_scan_ended(
            None,
            SimpleNamespace(ScanParameters=parameters, IsCompleted=True, PixelPosition=1),
        )
        self.assertEqual(self.scan.uuid, "next")
        self.assertIsNone(self.scan._data)

    def test_scan_checks_instrument_state_before_executing(self):
        execute = Mock()
        command = SimpleNamespace(CanExecute=Mock(return_value=False), Execute=execute)
        self.scan._microscope = SimpleNamespace(
            context=SimpleNamespace(Logic=SimpleNamespace(Scan=command, CurrentState="busy"))
        )
        self.scan._scanparameters = object()
        exceptions = SimpleNamespace(IncorrectStateError=RuntimeError)
        with patch.dict(sys.modules, {"nea_tools.utils.exceptions": exceptions}):
            with self.assertRaises(RuntimeError):
                self.scan.scan()
        execute.assert_not_called()

    def test_wait_for_scan_waits_for_delayed_end_event(self):
        finished = threading.Event()
        errors = []

        def wait():
            try:
                self.scan.wait_for_scan(timeout=2)
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()

        with patch("scan_control.sleep"):
            thread = threading.Thread(target=wait)
            thread.start()
            self.assertFalse(finished.wait(0.05))
            self.scan._on_scan_ended(
                None,
                SimpleNamespace(
                    ScanParameters=SimpleNamespace(Uuid="next"),
                    IsCompleted=True,
                    PixelPosition=1,
                ),
            )
            thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(self.scan.is_completed)

    def test_wait_timeouts_report_that_scan_may_still_be_running(self):
        with self.assertRaisesRegex(TimeoutError, "may still be running"):
            self.scan.wait_for_scan(timeout=0.01)
        with self.assertRaisesRegex(TimeoutError, "may still be running"):
            asyncio.run(self.scan.await_async(timeout=0.01))


class ScanProgressMonitorTests(unittest.TestCase):
    def _context(self, progress):
        return SimpleNamespace(Microscope=SimpleNamespace(Py=SimpleNamespace(RouteProgress=progress)))

    def test_progress_and_remaining_time_from_scan_duration(self):
        measurement = SimpleNamespace(is_scanning=True, duration=200.0)
        monitor = ScanProgressMonitor(measurement, self._context(0.25), Mock())
        self.assertEqual(monitor.read(), (0.25, 150.0))

    def test_duration_falls_back_to_scan_parameters(self):
        measurement = SimpleNamespace(
            is_scanning=True,
            scanparameters=SimpleNamespace(Duration=SimpleNamespace(TotalSeconds=40.0)),
        )
        monitor = ScanProgressMonitor(measurement, self._context(0.5), Mock())
        self.assertEqual(monitor.read(), (0.5, 20.0))

    def test_remaining_time_is_extrapolated_without_duration(self):
        measurement = SimpleNamespace(is_scanning=True)
        monitor = ScanProgressMonitor(measurement, self._context(0.0), Mock())
        with patch("scan_control.monotonic", return_value=10.0):
            self.assertEqual(monitor.read(), (0.0, None))
        monitor._context = self._context(0.25)
        with patch("scan_control.monotonic", return_value=40.0):
            self.assertEqual(monitor.read(), (0.25, 90.0))

    def test_nothing_is_reported_before_the_scan_runs(self):
        measurement = SimpleNamespace(is_scanning=False, duration=10.0)
        monitor = ScanProgressMonitor(measurement, self._context(1.0), Mock())
        self.assertIsNone(monitor.read())

    def test_reports_from_background_thread_and_ignores_errors(self):
        measurement = SimpleNamespace(is_scanning=True, duration=10.0)
        reports = []
        with ScanProgressMonitor(measurement, self._context(0.5), lambda *a: reports.append(a), interval=0.01):
            deadline = time.monotonic() + 2
            while not reports and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(reports[0], (0.5, 5.0))
        count = len(reports)
        time.sleep(0.05)
        self.assertEqual(len(reports), count)  # stopped on exit

        broken = ScanProgressMonitor(measurement, SimpleNamespace(), Mock(), interval=0.01)
        with broken:
            time.sleep(0.05)
        broken._callback.assert_not_called()

class InterferometerRangeTests(unittest.TestCase):
    def test_low_and_high_are_center_minus_and_plus_half_the_distance(self):
        self.assertEqual(interferometer_range(400, 800), (0.0, 800.0))
        self.assertEqual(interferometer_range(500, 300), (350.0, 650.0))
        self.assertEqual(interferometer_range(123.5, 0), (123.5, 123.5))

    def test_ends_are_kept_within_the_mirror_travel(self):
        self.assertEqual(interferometer_range(600, 800), (200.0, 800.0))
        self.assertEqual(interferometer_range(100, 400), (0.0, 300.0))
        self.assertEqual(interferometer_range(400, 1024), (0.0, 800.0))

    def test_invalid_values_raise(self):
        for center, distance in ((400, -1), (float("nan"), 10), (400, float("inf"))):
            with self.subTest(center=center, distance=distance):
                with self.assertRaises(ValueError):
                    interferometer_range(center, distance)

    def test_fourier_scan_uses_low_and_high_of_the_range(self):
        from step_scan_app import SingleMeasurementWorker, StepScanParameters

        shared = ModuleType("Nea.Client.SharedDefinitions")
        shared.Range = SimpleNamespace
        nea, client = ModuleType("Nea"), ModuleType("Nea.Client")
        nea.__path__, client.__path__ = [], []
        nea.Client, client.SharedDefinitions = client, shared
        measurement = Mock()
        measurement.__enter__ = Mock(return_value=measurement)
        measurement.__exit__ = Mock(return_value=False)
        measurement.data = {"O1A": [1.0]}
        fourier = Mock(return_value=measurement)
        handler = SimpleNamespace(connected=True, scan=SimpleNamespace(Fourier=fourier))
        context = SimpleNamespace(Logic=SimpleNamespace(DefaultScanParameters=SimpleNamespace(
            Spawn=lambda: SimpleNamespace(LaserSourceTargetWavelength=1.5)
        )))
        worker = SingleMeasurementWorker(
            handler, context, StepScanParameters(),
            fourier_parameters=dict(
                interferometer_center=600.0, interferometer_distance=300.0,
                spectral_pixels=512, averaging=2, integration_time=10.0,
            ),
        )
        errors = []
        worker.failed.connect(errors.append)
        with patch.dict(sys.modules, {
            "Nea": nea, "Nea.Client": client, "Nea.Client.SharedDefinitions": shared,
        }), patch("scan_control.ScanProgressMonitor"):
            worker.run()
        self.assertEqual(errors, [])
        # (low, high): the SDK's Fourier scan builds its Range from it.
        self.assertEqual(fourier.call_args.kwargs["PhysicalRangeM"], (450.0, 750.0))
        # No source: the SDK keeps the one active in neaSCAN.
        self.assertIsNone(fourier.call_args.kwargs["LaserSource"])


class TipStateTests(unittest.TestCase):
    def _context(self, approaching=False, contact=False, regulator=True, setpoint=False):
        return SimpleNamespace(
            Logic=SimpleNamespace(IsApproachingSample=approaching, IsInContactWithSample=contact),
            Microscope=SimpleNamespace(
                IsRegulatorOutputEnabled=regulator, IsRegulatorSetpointReachedZ=setpoint
            ),
        )

    def test_tip_state(self):
        self.assertEqual(read_tip_state(self._context(contact=True)), "contact")
        self.assertEqual(read_tip_state(self._context(approaching=True)), "approaching")
        self.assertEqual(
            read_tip_state(self._context(approaching=True, regulator=False)), "approaching"
        )
        self.assertEqual(read_tip_state(self._context(regulator=False)), "retracted")

    def test_a_retraction_by_another_program_is_seen(self):
        # The SDK's contact flag stays set.
        self.assertEqual(read_tip_state(self._context(contact=True, regulator=False)), "retracted")

    def test_contact_missed_by_the_sdk_is_seen(self):
        self.assertEqual(read_tip_state(self._context(setpoint=True)), "contact")
        # Another program is still approaching.
        self.assertEqual(read_tip_state(self._context()), "approaching")
        # The setpoint means nothing while the regulator is off.
        self.assertEqual(read_tip_state(self._context(regulator=False, setpoint=True)), "retracted")

    def test_monitor_reports_first_state_and_changes_only(self):
        context = self._context(regulator=False)
        reports = []
        monitor = TipStateMonitor(context, reports.append)
        monitor.poll()
        monitor.poll()
        context.Logic.IsApproachingSample = True
        monitor.poll()
        context.Logic.IsApproachingSample = False
        context.Logic.IsInContactWithSample = True
        context.Microscope.IsRegulatorOutputEnabled = True
        monitor.poll()
        self.assertEqual(reports, ["retracted", "approaching", "contact"])

        # A failing read (e.g. during disconnect) keeps the last state.
        monitor._context = SimpleNamespace()
        self.assertEqual(monitor.poll(), "contact")
        self.assertEqual(reports, ["retracted", "approaching", "contact"])

    def test_monitor_polls_in_background_until_stopped(self):
        context = self._context(contact=True)
        reports = []
        monitor = TipStateMonitor(context, reports.append, interval=0.01).start()
        try:
            deadline = time.monotonic() + 2
            while not reports and time.monotonic() < deadline:
                time.sleep(0.01)
            context.Microscope.IsRegulatorOutputEnabled = False
            deadline = time.monotonic() + 2
            while len(reports) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            monitor.stop()
        self.assertEqual(reports, ["contact", "retracted"])
        context.Logic.IsApproachingSample = True
        time.sleep(0.05)
        self.assertEqual(reports, ["contact", "retracted"])


class FakePixels:
    """Pixels of the live preview: only fetched while they are observed."""

    class Event(list):
        def __iadd__(self, handler):
            self.append(handler)
            return self

        def __isub__(self, handler):
            self.remove(handler)
            return self

    def __init__(self, values, count):
        self.values = values
        self.count = count
        self.CollectionRangeChanged = self.Event()

    @property
    def IsObserved(self):
        return bool(self.CollectionRangeChanged)

    @property
    def RawLoadedCount(self):
        return self.count if self.IsObserved else 0


class LiveImageMonitorTests(unittest.TestCase):
    def setUp(self):
        self.preview = SimpleNamespace(ScanParameters=SimpleNamespace(Uuid="old"), pixels={})
        self.context = SimpleNamespace(Microscope=SimpleNamespace(Preview=self.preview))
        # The .NET side: which channels have pixels, and their values.
        for name, function in (
            ("_pixels", lambda monitor, name: self.preview.pixels.get(name)),
            ("_image", staticmethod(lambda pixels: pixels.values.copy())),
        ):
            patcher = patch.object(LiveImageMonitor, name, function)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _measure(self, count):
        for name, factor in (("O2A", 1.0), ("Z", 10.0)):
            values = np.full((3, 4), np.nan)
            values.flat[:count] = factor * np.arange(count)
            self.preview.pixels[name] = FakePixels(values, count)

    def _wait(self, condition):
        deadline = time.monotonic() + 3
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(condition())

    def test_reports_the_image_of_the_new_scan_as_it_grows(self):
        self._measure(12)
        images = []
        with LiveImageMonitor(self.context, images.append, interval=0.01):
            time.sleep(0.05)
            self.assertEqual(images, [])  # The scan shown before.
            self._measure(0)
            self.preview.ScanParameters.Uuid = "new"
            time.sleep(0.05)
            self.assertEqual(images, [])  # Nothing measured yet.
            self._measure(5)
            self._wait(lambda: images and np.isfinite(images[-1]["Z"]).sum() == 5)
            count = len(images)
            time.sleep(0.05)
            self.assertEqual(len(images), count)  # Nothing added.
            self._measure(9)
            self._wait(lambda: np.isfinite(images[-1]["Z"]).sum() == 9)
        self.assertEqual(sorted(images[-1]), ["O2A", "Z"])
        np.testing.assert_array_equal(images[-1]["Z"][1], [40, 50, 60, 70])
        # The channels are only fetched during the scan.
        self.assertFalse(any(pixels.IsObserved for pixels in self.preview.pixels.values()))
        reported = len(images)
        self._measure(12)
        time.sleep(0.05)
        self.assertEqual(len(images), reported)

    def test_an_error_ends_the_live_image_only(self):
        self.preview.pixels = None
        images = []
        with patch("sys.stderr"), LiveImageMonitor(self.context, images.append, interval=0.01) as monitor:
            self.preview.ScanParameters.Uuid = "new"
            self._wait(lambda: not monitor._thread.is_alive())
        with patch("sys.stderr"), LiveImageMonitor(SimpleNamespace(), images.append) as monitor:
            self.assertIsNone(monitor._thread)
        self.assertEqual(images, [])

    def test_partial_image_leaves_the_rest_unmeasured(self):
        data = {"Z": np.arange(12).reshape(3, 4)}
        image = partial_image(data, 0.5)["Z"]
        np.testing.assert_array_equal(image[0], [0, 1, 2, 3])
        np.testing.assert_array_equal(np.isnan(image[1]), [False, False, True, True])
        self.assertTrue(np.isnan(image[2]).all())
        np.testing.assert_array_equal(partial_image(data, 1.0)["Z"], data["Z"])


class MoveTipTests(unittest.TestCase):
    def test_move_uses_the_sdk_at_its_default_speed(self):
        module = SimpleNamespace(MoveTipPosition=Mock())
        with patch.dict(sys.modules, {
            "nea_tools": SimpleNamespace(), "nea_tools.logic": SimpleNamespace(),
            "nea_tools.logic.move_tip_position": module,
        }):
            move_tip(48, 51.5)
            module.MoveTipPosition.assert_called_once_with(48.0, 51.5, 0.001)
            with self.assertRaises(ValueError):
                move_tip(float("nan"), 50)
            module.MoveTipPosition.assert_called_once()


class TipPositionTests(unittest.TestCase):
    def _context(self, x, y):
        return SimpleNamespace(
            Microscope=SimpleNamespace(TipPhysicalPosition=SimpleNamespace(X=x, Y=y, Z=0.6, M=0.0))
        )

    def test_monitor_reports_every_new_position_once(self):
        context, reports = self._context(50, 50), []
        monitor = TipPositionMonitor(context, lambda *position: reports.append(position))
        monitor.poll()
        monitor.poll()
        context.Microscope.TipPhysicalPosition.X = 51.25
        monitor.poll()
        self.assertEqual(reports, [(50.0, 50.0), (51.25, 50.0)])
        # An unknown position or a failing read keeps the last one.
        context.Microscope.TipPhysicalPosition.Y = float("nan")
        self.assertEqual(monitor.poll(), (51.25, 50.0))
        monitor._context = SimpleNamespace()
        self.assertEqual(monitor.poll(), (51.25, 50.0))
        self.assertEqual(len(reports), 2)

    def test_monitor_follows_in_background_until_stopped(self):
        context, reports = self._context(50, 50), []
        monitor = TipPositionMonitor(context, lambda *position: reports.append(position), interval=0.01)
        with_position = monitor.start()
        self.assertIs(with_position, monitor)
        try:
            for x in (50.0, 50.5):
                context.Microscope.TipPhysicalPosition.X = x
                deadline = time.monotonic() + 2
                while (x, 50.0) not in reports and time.monotonic() < deadline:
                    time.sleep(0.005)
        finally:
            monitor.stop()
        self.assertEqual(reports, [(50.0, 50.0), (50.5, 50.0)])
        context.Microscope.TipPhysicalPosition.X = 60.0
        time.sleep(0.05)
        self.assertEqual(len(reports), 2)


if __name__ == "__main__":
    unittest.main()
