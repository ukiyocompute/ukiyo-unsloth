"""No way out of a session leaves a rental billing: interrupts and errors at the unlucky moments."""
import os
import signal
import unittest
from unittest import mock

from helpers import Base, FakeTunnel, ScriptedConsole

from ukiyo_unsloth import cli
from ukiyo_unsloth.core.api import UkiyoApi
from ukiyo_unsloth.core.rental import Rental


class CleanupTest(Base):
    def setUp(self):
        super().setUp()
        self.login()

    def studio(self, console=None, **options):
        self.console = console or ScriptedConsole(self.fake, **options)
        return cli.main(["studio", "--cap", "1.50", "--results", str(self.work / "out")],
                        console=self.console, make_remote=self.make_remote)

    def assert_nothing_left(self):
        self.assertEqual(len(self.fake.rentals), 1)
        self.assertEqual(self.statuses(), ["TERMINATED"])
        self.assertFalse(self.session_file().exists())

    def accepted_then(self, action):
        """Ukiyo accepts the rent request; `action` happens before the tool has seen the answer."""
        real, calls = UkiyoApi.rent, []
        def rent(api, idem, **body):
            answer = real(api, idem, **body)
            calls.append(idem)
            if len(calls) == 1:
                action()
            return answer
        patch = mock.patch.object(UkiyoApi, "rent", rent)
        patch.start()
        self.addCleanup(patch.stop)
        return calls

    def test_ctrl_c_between_acceptance_and_the_answer(self):
        def interrupt():
            raise KeyboardInterrupt
        calls = self.accepted_then(interrupt)
        self.assertEqual(self.studio(), 130)
        self.assert_nothing_left()
        self.assertEqual(len(set(calls)), 1)                        # found again by the same key, not rented twice
        self.assertEqual(self.log, [])

    def test_sigterm_and_sighup_between_acceptance_and_the_answer(self):
        for name in ("SIGTERM", "SIGHUP"):
            with self.subTest(name):
                self.fake.rentals.clear()
                self.accepted_then(lambda: os.kill(os.getpid(), getattr(signal, name)))
                self.assertEqual(self.studio(), 130)
                self.assert_nothing_left()

    def test_disk_error_while_noting_the_new_rental_does_not_lose_it(self):
        real, saves = Rental.save, []
        def save(rental):
            saves.append(1)
            if len(saves) == 2:                                     # the first save is the request; this is the answer
                raise OSError(28, "No space left on device")
            return real(rental)
        with mock.patch.object(Rental, "save", save):
            self.assertEqual(self.studio(answers=["n"], interrupt_after=8), 0)
        self.assert_nothing_left()
        self.assertIn("Final charge", self.console.text)

    def test_request_that_could_not_be_saved_is_never_sent(self):
        def save(rental):
            raise OSError(28, "No space left on device")
        with mock.patch.object(Rental, "save", save):
            self.assertEqual(self.studio(), 1)
        self.assertEqual(self.fake.counts.get("rent", 0), 0)       # not at the start and not during tidy-up
        self.assertEqual(self.fake.rentals, {})
        self.assertIn("No space left on device", self.console.text)

    def test_terminal_that_has_gone_away_does_not_block_the_stop(self):
        console = ScriptedConsole(self.fake, answers=["n"], interrupt_after=8)
        real, state = console.say, {"gone": False}
        def say(text=""):
            if text.startswith("Stopping the GPU session"):
                state["gone"] = True
            if state["gone"]:
                raise BrokenPipeError(32, "Broken pipe")
            real(text)
        console.say = say
        self.studio(console)
        self.assert_nothing_left()

    def test_real_console_swallows_a_closed_terminal(self):
        from ukiyo_unsloth.core.console import Console
        with mock.patch("builtins.print", side_effect=BrokenPipeError(32, "Broken pipe")):
            Console().say("anything")

    def test_repeated_interrupts_during_the_stop_cannot_abandon_it(self):
        console = ScriptedConsole(self.fake, answers=["n"], interrupt_after=8)
        real_sleep, real_say, state = console.sleep, console.say, {"stopping": False, "sleeps": 0, "says": 0}
        self.fake.fail_next("terminate", 503, "UNAVAILABLE")        # the first stop attempt has to wait and retry
        def sleep(seconds):
            if state["stopping"] and state["sleeps"] < 2:
                state["sleeps"] += 1
                raise KeyboardInterrupt                             # Ctrl-C while the stop is waiting, twice
            real_sleep(seconds)
        def say(text=""):
            if text.startswith("Stopping the GPU session"):
                state["stopping"] = True
            if text.startswith("Still stopping") and state["says"] < 2:
                state["says"] += 1
                raise KeyboardInterrupt                             # and again while the notice is being printed
            real_say(text)
        console.sleep, console.say = sleep, say
        self.assertEqual(self.studio(console), 0)
        self.assertEqual((state["sleeps"], state["says"]), (2, 2))
        self.assert_nothing_left()

    def test_real_signals_during_the_stop_are_held_and_then_dropped(self):
        console = ScriptedConsole(self.fake, answers=["n"], interrupt_after=8)
        real_sleep, real_say, state = console.sleep, console.say, {"stopping": False, "sent": 0}
        self.fake.fail_next("terminate", 503, "UNAVAILABLE")
        def say(text=""):
            if text.startswith("Stopping the GPU session"):
                state["stopping"] = True
            real_say(text)
        def sleep(seconds):
            if state["stopping"] and state["sent"] < 3:
                os.kill(os.getpid(), (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)[state["sent"]])
                state["sent"] += 1
            real_sleep(seconds)
        console.sleep, console.say = sleep, say
        before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        self.assertEqual(self.studio(console), 0)                   # none of the three cut the stop short
        self.assertEqual(state["sent"], 3)
        self.assertIn("Final charge", self.console.text)
        self.assert_nothing_left()
        after = {number: signal.getsignal(number) for number in before}
        self.assertEqual(after, {number: cli._interrupt for number in (signal.SIGTERM, signal.SIGHUP)} | {signal.SIGINT: before[signal.SIGINT]})
        self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, []), set())     # nothing is left held

    def test_signal_at_the_first_instant_of_a_stop_cannot_abandon_it(self):
        self.running_session()
        from ukiyo_unsloth.core import launch
        real = launch._hold_signals
        def hold():
            mask = real()
            os.kill(os.getpid(), signal.SIGHUP)                     # arrives the moment the stop begins
            os.kill(os.getpid(), signal.SIGINT)
            return mask
        console = ScriptedConsole(self.fake)
        with mock.patch.object(launch, "_hold_signals", hold):
            self.assertEqual(cli.main(["stop"], console=console), 0)
        self.assertIn("Final charge", console.text)
        self.assert_nothing_left()
        self.assertEqual(signal.pthread_sigmask(signal.SIG_BLOCK, []), set())

    def test_stop_from_another_thread_still_stops(self):
        import threading
        self.running_session()
        console, result = ScriptedConsole(self.fake), []
        worker = threading.Thread(target=lambda: result.append(cli.main(["stop"], console=console)))
        worker.start()
        worker.join(30)
        self.assertEqual(result, [0])
        self.assert_nothing_left()

    def test_stop_command_interrupted_twice_still_stops(self):
        self.running_session()
        console = ScriptedConsole(self.fake)
        real_sleep, state = console.sleep, {"n": 0}
        self.fake.fail_next("terminate", 503, "UNAVAILABLE")
        def sleep(seconds):
            state["n"] += 1
            if state["n"] <= 2:
                raise KeyboardInterrupt
            real_sleep(seconds)
        console.sleep = sleep
        self.assertEqual(cli.main(["stop"], console=console), 0)
        self.assertIn("Final charge", console.text)
        self.assert_nothing_left()

    def test_save_that_fails_at_the_last_step_leaves_no_file_and_sends_nothing(self):
        with mock.patch("os.fsync", side_effect=OSError(5, "Input/output error")):
            self.assertEqual(self.studio(), 1)
        self.assertEqual(self.fake.counts.get("rent", 0), 0)
        self.assertEqual(sorted(p.name for p in self.session_file().parent.iterdir()), ["credentials.json"])

    def test_sigterm_while_studio_is_open(self):
        console = ScriptedConsole(self.fake, answers=["n"])
        real = console.sleep
        def sleep(seconds, count=[0]):
            real(seconds)
            count[0] += 1
            if count[0] == 8:
                os.kill(os.getpid(), signal.SIGTERM)
        console.sleep = sleep
        self.assertEqual(self.studio(console), 0)
        self.assert_nothing_left()
        self.assertTrue(self.calls("tunnel"))

    def running_session(self, provision_seconds=30):
        self.fake.provision_seconds = provision_seconds
        api = UkiyoApi(token=self.account["token"])
        Rental(api, "unsloth").start(api.offers()[0], 150)
        if provision_seconds == 30:
            self.fake.advance(60)

    def test_rejoin_that_cannot_get_access_stops_the_session(self):
        self.running_session()
        self.fake.fail_next("reveal", 500, "INTERNAL_ERROR")
        self.assertEqual(self.studio(), 1)
        self.assertIn("so it was stopped", self.console.text)
        self.assert_nothing_left()
        self.assertEqual(len(self.fake.bodies["rent"]), 1)

    def test_rejoin_that_cannot_read_the_session_stops_it(self):
        self.running_session()
        self.fake.fail_next("rental", 503, "UNAVAILABLE")
        self.assertEqual(self.studio(), 1)
        self.assert_nothing_left()

    def test_ctrl_c_while_rejoining_a_starting_session_stops_it(self):
        self.running_session(provision_seconds=10_000)
        self.assertEqual(self.studio(interrupt_after=2), 130)
        self.assert_nothing_left()

    def test_tunnel_that_fails_to_close_does_not_block_the_stop(self):
        def broken_close(tunnel):
            raise OSError("tunnel process is gone")
        with mock.patch.object(FakeTunnel, "close", broken_close):
            self.assertEqual(self.studio(answers=["n"], interrupt_after=8), 1)
        self.assert_nothing_left()

    def test_ctrl_c_during_the_stop_itself_keeps_stopping(self):
        console = ScriptedConsole(self.fake, answers=["n"], interrupt_after=8)
        real, state = console.sleep, {"armed": False}
        def sleep(seconds):
            if state["armed"] and not state.get("fired"):
                state["fired"] = True
                raise KeyboardInterrupt
            real(seconds)
        def say(text="", real_say=console.say):
            if text.startswith("Stopping the GPU session"):
                state["armed"] = True
            real_say(text)
        console.sleep, console.say = sleep, say
        self.assertEqual(self.studio(console), 0)
        self.assertIn("Still stopping", self.console.text)
        self.assert_nothing_left()


if __name__ == "__main__":
    unittest.main()
