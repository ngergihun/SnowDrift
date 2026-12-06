import asyncio
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from scan_control import CustomWhiteLightScan, neaSNOM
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

    def test_connect_in_worker_thread_then_depart_and_disconnect(self):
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
                microscope.close(depart=True)

        depart.assert_called_once_with()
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

    def test_stale_sdk_context_is_rejected_and_disconnected(self):
        stale = ModuleType("nea_tools.logic.scan")
        stale.context = object()
        sdk = SimpleNamespace(disconnect=Mock())

        async def connect(*args):
            return object()

        sdk.connect = connect
        loop = asyncio.new_event_loop()
        microscope = neaSNOM("dll", "fingerprint")
        with patch.dict(sys.modules, {
            "nest_asyncio": SimpleNamespace(apply=Mock()),
            "nea_tools.logic.scan": stale,
        }):
            with patch("scan_control._import_nea_tools", return_value=sdk):
                with patch("scan_control.asyncio.get_event_loop", return_value=loop):
                    try:
                        with self.assertRaisesRegex(ConnectionError, "earlier SDK connection"):
                            microscope.connect_to_sensor()
                    finally:
                        loop.close()
        sdk.disconnect.assert_called_once_with()
        self.assertFalse(microscope.connected)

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

    def test_disconnect_worker_retries_without_departure(self):
        microscope = SimpleNamespace(close=Mock(side_effect=[RuntimeError("departure failed"), None]))
        worker = InstrumentDisconnectWorker(microscope)
        errors, disconnected = [], []
        worker.failed.connect(errors.append)
        worker.disconnected.connect(lambda: disconnected.append(True))
        worker.run()
        self.assertEqual(microscope.close.call_count, 2)
        microscope.close.assert_any_call(depart=True)
        microscope.close.assert_called_with()
        self.assertIn("departure failed", errors[0])
        self.assertEqual(disconnected, [True])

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
        CustomWhiteLightScan(microscope, mirror_pos=12, LaserSourceTargetWavelength=1.5)
        params.set_LaserSourceTargetWavelength.assert_called_once_with(1.5)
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


if __name__ == "__main__":
    unittest.main()
