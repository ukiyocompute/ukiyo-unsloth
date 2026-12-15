import json
import stat
import unittest
from pathlib import Path

from helpers import Base, ScriptedConsole

from ukiyo_unsloth import cli


class SetupTest(Base):
    def login_file(self):
        return Path(self.tmp.name) / ".ukiyo" / "credentials.json"

    def test_new_computer_reaches_a_funded_account_in_one_command(self):
        self.fake.auto_pay_seconds = None
        console = ScriptedConsole(self.fake, ["yes", "50", "y", "10.00"])
        paid = []
        real_sleep = console.sleep
        def sleep(seconds):
            real_sleep(seconds)
            if self.fake.topups and not paid:
                paid.append(self.fake.pay_topup(next(iter(self.fake.topups))))
        console.sleep = sleep
        self.assertEqual(cli.main(["setup"], console=console), 0)
        saved = json.loads(self.login_file().read_text())
        self.assertEqual(saved["apiUrl"], self.server.url)
        self.assertEqual(stat.S_IMODE(self.login_file().stat().st_mode), 0o600)
        self.assertEqual(self.fake.bodies["signup"][0]["budgetLimitMinor"], 5000)
        self.assertEqual(self.fake.bodies["signup"][0]["termsAcceptance"],
                         {"version": "2026-10-10", "sha256": "a" * 64, "accepted": True})
        self.assertEqual(self.fake.bodies["topups"][0], {"amountMinor": 1000})
        self.assertTrue(console.opened[0].startswith("https://checkout.stripe.com/"))
        self.assertIn("Balance: $10.00", console.text)
        self.assertNotIn(saved["token"], console.text)
        self.assertIn("u-kiyo.ai/terms", console.text)

    def test_terms_must_be_accepted(self):
        console = ScriptedConsole(self.fake, ["no"])
        self.assertEqual(cli.main(["setup"], console=console), 1)
        self.assertFalse(self.login_file().exists())
        self.assertEqual(self.fake.counts.get("signup", 0), 0)

    def test_limit_below_five_dollars_is_asked_again(self):
        console = ScriptedConsole(self.fake, ["yes", "2", "abc", "5.00", "n"])
        self.assertEqual(cli.main(["setup"], console=console), 0)
        self.assertEqual(self.fake.bodies["signup"][0]["budgetLimitMinor"], 500)

    def test_existing_login_is_detected_and_left_alone(self):
        self.login()
        before = self.login_file().read_bytes()
        console = ScriptedConsole(self.fake, ["n"])
        self.assertEqual(cli.main(["setup"], console=console), 0)
        self.assertEqual(self.login_file().read_bytes(), before)
        self.assertEqual(self.fake.counts.get("signup", 0), 0)
        self.assertIn("already has a Ukiyo login", console.text)
        self.assertIn("Balance: $5.00", console.text)

    def test_flags_work_without_a_keyboard(self):
        console = ScriptedConsole(self.fake, interactive=False)
        code = cli.main(["setup", "--accept-terms", "2026-10-10", "--limit", "20", "--no-funds"], console=console)
        self.assertEqual(code, 0)
        self.assertEqual(console.asked, [])
        self.assertTrue(self.login_file().exists())
        console = ScriptedConsole(self.fake, interactive=False)
        self.assertEqual(cli.main(["setup", "--accept-terms", "1999-01-01", "--limit", "20"], console=console), 0)

    def test_wrong_terms_version_creates_nothing(self):
        console = ScriptedConsole(self.fake, interactive=False)
        self.assertEqual(cli.main(["setup", "--accept-terms", "1999-01-01", "--limit", "20"], console=console), 1)
        self.assertFalse(self.login_file().exists())

    def test_studio_without_a_login_runs_setup_first(self):
        console = ScriptedConsole(self.fake, ["yes", "50", "n"], interrupt_after=None)
        code = cli.main(["studio", "--cap", "1.00"], console=console, make_remote=self.make_remote)
        self.assertEqual(code, 1)                                    # account exists now, but no funds yet
        self.assertTrue(self.login_file().exists())
        self.assertIn("Setting one up first", console.text)
        self.assertIn("Your balance is $0.00", console.text)
        self.assertEqual(self.fake.counts.get("rent", 0), 0)

    def test_without_keyboard_or_login_it_says_what_to_run(self):
        console = ScriptedConsole(self.fake, interactive=False)
        self.assertEqual(cli.main(["studio", "--cap", "1.00"], console=console), 1)
        self.assertIn("ukiyo-unsloth setup", console.text)


if __name__ == "__main__":
    unittest.main()
