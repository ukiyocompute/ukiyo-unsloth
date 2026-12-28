import json
import unittest

from helpers import Base, ScriptedConsole

from ukiyo_unsloth import cli
from ukiyo_unsloth.unsloth import STUDIO_RESULTS


class StudioTest(Base):
    def run_studio(self, *extra, answers=(), interrupt_after=8, interactive=True):
        self.console = ScriptedConsole(self.fake, answers, interactive=interactive, interrupt_after=interrupt_after)
        argv = ["studio", "--gpu", "RTX 4090", "--cap", "1.50", "--results", str(self.work / "out"), *extra]
        return cli.main(argv, console=self.console, make_remote=self.make_remote)

    def password(self):
        line = next(text for text in self.console.said if text.startswith("Studio password: "))
        return line.split(": ", 1)[1]

    def test_full_run_rents_installs_serves_and_ends_on_ctrl_c(self):
        self.login()
        code = self.run_studio(answers=["n"])
        self.assertEqual(code, 0)
        self.assertEqual(self.fake.bodies["rent"], [{"gpuModel": "RTX4090", "gpuCount": 1,
                                                     "maxHourlyPriceMinor": 76, "budgetMinor": 150}])
        self.assertEqual([entry[1] for entry in self.calls("stream")], ["install", "studio"])
        self.assertEqual(self.calls("tunnel"), [("tunnel", 8888)])
        self.assertEqual(self.console.opened, ["http://127.0.0.1:45678"])
        self.assertIn("never costs more than $1.50", self.console.text)
        self.assertIn("Final charge: $", self.console.text)
        self.assertEqual(self.statuses(), ["TERMINATED"])
        self.assertTrue(self.remotes[0].tunnels[0].closed)
        self.assertFalse(self.session_file().exists())

    def test_password_goes_on_stdin_only_and_is_hidden_from_output(self):
        self.login()
        self.remote_options = {"lines": {"studio": ["echo of PASSWORD-PLACEHOLDER", "studio-ready"]}}
        self.run_studio(answers=["n"])
        password = self.password()
        self.assertGreaterEqual(len(password), 12)
        _, _, argv, stdin, hide = self.calls("stream")[1]
        self.assertEqual(stdin, password + "\n")
        self.assertEqual(hide, (password,))
        self.assertFalse(any(password in argument for argument in argv))
        self.assertEqual(sum(password in text for text in self.console.said), 1)    # shown once, to the customer

    def test_private_key_and_token_never_appear(self):
        self.login()
        self.run_studio(answers=["n"])
        everything = self.console.text + json.dumps([str(entry) for entry in self.log if entry[0] != "stream"])
        self.assertNotIn("PRIVATE KEY", self.console.text)
        self.assertNotIn(self.account["token"], everything)

    def test_refusal_is_shown_and_nothing_is_left_running(self):
        self.login()
        self.fake.offers[0]["available"] = False          # listed, but Ukiyo cannot rent it at this price now
        code = self.run_studio()
        self.assertEqual(code, 1)
        self.assertIn("No eligible RTX4090 x1 within hourly ceiling 76 cents", self.console.text)
        self.assertIn("Nothing was charged", self.console.text)
        self.assertEqual(self.fake.rentals, {})
        self.assertFalse(self.session_file().exists())
        self.assertEqual(self.log, [])

    def test_install_failure_ends_the_rental(self):
        self.login()
        self.remote_options = {"codes": {"install": 1}}
        code = self.run_studio(interrupt_after=None)
        self.assertEqual(code, 1)
        self.assertIn("could not be installed", self.console.text)
        self.assertEqual(self.statuses(), ["TERMINATED"])
        self.assertEqual(self.calls("tunnel"), [])
        self.assertFalse(self.session_file().exists())

    def test_ctrl_c_while_the_gpu_is_starting_ends_the_rental(self):
        self.login()
        self.fake.provision_seconds = 10_000
        code = self.run_studio(interrupt_after=2)
        self.assertEqual(code, 130)
        self.assertEqual(self.statuses(), ["TERMINATED"])
        self.assertEqual(self.log, [])

    def test_results_are_copied_before_the_rental_ends_when_accepted(self):
        self.login()
        terminated_at_copy = []
        make = self.make_remote
        def watching(access):
            remote = make(access)
            fetch = remote.fetch_folder
            def fetch_folder(folder, destination):
                terminated_at_copy.append(self.fake.counts.get("terminate", 0))
                return fetch(folder, destination)
            remote.fetch_folder = fetch_folder
            return remote
        self.make_remote = watching
        self.remote_options = {"sizes": {STUDIO_RESULTS[0]: 3 * 1024 ** 2}}
        self.run_studio(answers=["y"])
        fetches = self.calls("fetch")
        self.assertEqual(len(fetches), 1)
        self.assertEqual(fetches[0][1], STUDIO_RESULTS[0])
        self.assertIn("(3 MB)", "".join(self.console.asked))
        self.assertIn("Copying is billed time", "".join(self.console.asked))
        self.assertTrue(list((self.work / "out").glob("*/adapter_model.safetensors")))
        self.assertEqual(terminated_at_copy, [0])                  # the GPU was still there while copying
        self.assertEqual(self.fake.counts["terminate"], 1)
        self.assertEqual(self.statuses(), ["TERMINATED"])

    def test_a_failed_copy_still_ends_the_rental(self):
        self.login()
        self.remote_options = {"sizes": {STUDIO_RESULTS[0]: 5}, "fail_fetch": True}
        code = self.run_studio(answers=["y"])
        self.assertEqual(code, 0)
        self.assertIn("The results were not copied", self.console.text)
        self.assertEqual(self.statuses(), ["TERMINATED"])

    def test_second_studio_rejoins_instead_of_renting_again(self):
        self.login()
        # First process dies hard after Studio is up: simulate by raising something no handler stops for.
        class Died(BaseException):
            pass
        from ukiyo_unsloth.core import launch
        original = launch.finish
        launch.finish = lambda console, rental: None
        self.addCleanup(setattr, launch, "finish", original)
        self.console = ScriptedConsole(self.fake)
        def die(seconds, real=self.console.sleep, count=[0]):
            real(seconds)
            count[0] += 1
            if count[0] >= 8:
                raise Died
        self.console.sleep = die
        with self.assertRaises(Died):
            cli.main(["studio", "--cap", "1.50"], console=self.console, make_remote=self.make_remote)
        first_password = self.password()
        self.assertTrue(self.session_file().exists())
        self.assertEqual(self.statuses(), ["ACTIVE"])
        launch.finish = original
        self.log.clear()
        code = self.run_studio(answers=["n"], interrupt_after=3)
        self.assertEqual(code, 0)
        self.assertEqual(len(self.fake.rentals), 1)
        self.assertEqual(len(self.fake.bodies["rent"]), 1)
        self.assertIn("still running and still being billed", self.console.text)
        self.assertEqual([entry[1] for entry in self.calls("stream")], ["studio"])      # no second install
        self.assertEqual(self.password(), first_password)
        self.assertEqual(self.statuses(), ["TERMINATED"])

    def test_session_that_reached_its_cap_is_reported(self):
        self.login()
        self.console = ScriptedConsole(self.fake)
        code = cli.main(["studio", "--cap", "0.10"], console=self.console, make_remote=self.make_remote)
        self.assertEqual(code, 0)
        self.assertIn("The GPU session has ended at Ukiyo", self.console.text)
        self.assertIn("reached your budget cap", self.console.text)
        self.assertNotIn("provider spending guard", self.console.text)
        self.assertIn("Final charge: $0.10", self.console.text)

    def test_session_stopped_by_the_provider_guard_is_reported(self):
        self.login()
        self.fake.cap_stop_reason = "PROVIDER_STOP_97"
        self.console = ScriptedConsole(self.fake)
        code = cli.main(["studio", "--cap", "0.10"], console=self.console, make_remote=self.make_remote)
        self.assertEqual(code, 0)
        self.assertIn("The GPU session has ended at Ukiyo", self.console.text)
        self.assertIn("provider spending guard", self.console.text)
        self.assertNotIn("budget cap", self.console.text)
        self.assertIn("Final charge: $0.10", self.console.text)

    def test_cap_above_balance_is_refused_before_renting(self):
        self.login(balance=100)
        code = self.run_studio()
        self.assertEqual(code, 1)
        self.assertIn("Your balance is $1.00", self.console.text)
        self.assertEqual(self.fake.counts.get("rent", 0), 0)

    def test_unknown_gpu_lists_what_is_offered(self):
        self.login()
        self.console = ScriptedConsole(self.fake)
        code = cli.main(["studio", "--gpu", "RTX 9090", "--cap", "1"], console=self.console, make_remote=self.make_remote)
        self.assertEqual(code, 1)
        self.assertIn("RTX4090", self.console.text)
        self.assertEqual(self.fake.counts.get("rent", 0), 0)

    def test_cap_is_asked_when_left_out_and_never_defaulted(self):
        self.login()
        self.console = ScriptedConsole(self.fake, ["2.25", "n"], interrupt_after=8)
        cli.main(["studio"], console=self.console, make_remote=self.make_remote)
        self.assertEqual(self.fake.bodies["rent"][0]["budgetMinor"], 225)
        self.console = ScriptedConsole(self.fake, interactive=False)
        self.assertEqual(cli.main(["studio"], console=self.console, make_remote=self.make_remote), 1)
        self.assertIn("--cap", self.console.text)
        self.assertEqual(len(self.fake.bodies["rent"]), 1)

    def test_only_single_gpu_sessions_can_be_asked_for(self):
        with self.assertRaises(SystemExit):
            cli.main(["studio", "--count", "2", "--cap", "1"], console=ScriptedConsole(self.fake))
        self.assertEqual(self.fake.counts.get("rent", 0), 0)

    def test_stop_command_ends_a_session_left_behind(self):
        self.login()
        from ukiyo_unsloth.core.api import UkiyoApi
        from ukiyo_unsloth.core.rental import Rental
        api = UkiyoApi(token=self.account["token"])
        Rental(api, "unsloth").start(api.offers()[0], 150)
        self.console = ScriptedConsole(self.fake)
        self.assertEqual(cli.main(["stop"], console=self.console), 0)
        self.assertIn("Final charge", self.console.text)
        self.assertEqual(self.statuses(), ["TERMINATED"])
        self.console = ScriptedConsole(self.fake)
        cli.main(["stop"], console=self.console)
        self.assertIn("No GPU session was started from this computer", self.console.text)


if __name__ == "__main__":
    unittest.main()
