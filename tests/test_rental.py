import json
import stat
import unittest

from helpers import Base, ScriptedConsole

from ukiyo_unsloth.core.api import ApiError, UkiyoApi
from ukiyo_unsloth.core.rental import Rental, RentalError, find_offer, money, to_minor


class MoneyTest(unittest.TestCase):
    def test_amounts(self):
        self.assertEqual([to_minor(t) for t in ("3", "3.5", "3.50", "$0.75", "0.05")], [300, 350, 350, 75, 5])
        self.assertEqual([to_minor(t) for t in ("", "abc", "1.234", "-1", "1.", "1e3", "1,50")], [None] * 7)
        self.assertEqual(money(350), "$3.50")

    def test_find_offer_ignores_case_spaces_and_nvidia(self):
        offers = [{"gpuModel": "RTX4090", "name": "NVIDIA RTX 4090", "gpuCount": 1, "hourlyPriceMinor": 80},
                  {"gpuModel": "RTX4090", "name": "NVIDIA RTX 4090", "gpuCount": 2, "hourlyPriceMinor": 160},
                  {"gpuModel": "RTX5090", "name": "NVIDIA RTX 5090", "gpuCount": 1, "hourlyPriceMinor": 108}]
        self.assertEqual(find_offer(offers, "rtx 4090")["hourlyPriceMinor"], 80)
        self.assertEqual(find_offer(offers, "NVIDIA RTX 4090", 2)["hourlyPriceMinor"], 160)
        self.assertEqual(find_offer(offers, "RTX5090")["gpuModel"], "RTX5090")
        self.assertIsNone(find_offer(offers, "RTX 409"))
        self.assertIsNone(find_offer(offers, ""))


class RentalTest(Base):
    def setUp(self):
        super().setUp()
        self.login()
        self.api = UkiyoApi(token=self.account["token"])
        self.console = ScriptedConsole(self.fake)
        self.rental = Rental(self.api, "unsloth", sleep=self.console.sleep)
        self.offer = self.api.offers()[0]

    def test_request_is_saved_privately_before_it_is_sent(self):
        seen = {}
        original = self.api.rent
        def rent(idem, **body):
            seen["file"] = json.loads(self.session_file().read_text())
            return original(idem, **body)
        self.api.rent = rent
        self.rental.start(self.offer, 150)
        self.assertEqual(seen["file"]["request"]["budgetMinor"], 150)
        self.assertIsNone(seen["file"]["rentalId"])
        self.assertEqual(stat.S_IMODE(self.session_file().stat().st_mode), 0o600)
        self.assertNotIn("PRIVATE KEY", self.session_file().read_text())

    def test_cap_and_price_ceiling_reach_ukiyo_unchanged(self):
        self.rental.start(self.offer, 150)
        self.assertEqual(self.fake.bodies["rent"][-1], {"gpuModel": "RTX4090", "gpuCount": 1,
                                                        "maxHourlyPriceMinor": 76, "budgetMinor": 150})

    def test_a_refusal_leaves_no_file_and_no_rental(self):
        self.fake.offers[0]["available"] = False
        with self.assertRaises(ApiError):
            self.rental.start(self.offer, 150)
        self.assertFalse(self.session_file().exists())
        self.assertEqual(self.fake.rentals, {})

    def test_a_lost_answer_is_retried_with_the_same_key(self):
        self.fake.drop_next("rent")
        self.rental.start(self.offer, 150)
        keys = self.fake.keys_received("rent")
        self.assertEqual(len(keys), 2)
        self.assertEqual(len(set(keys)), 1)
        self.assertEqual(len(self.fake.rentals), 1)

    def test_wait_active_then_access_then_stop_with_final_charge(self):
        self.rental.start(self.offer, 150)
        view = self.rental.wait_active()
        self.assertEqual(view["status"], "ACTIVE")
        access = self.rental.access()
        self.assertEqual(access["deploymentId"], self.rental.record["deploymentId"])
        self.assertNotIn("PRIVATE KEY", self.session_file().read_text())
        self.fake.advance(600)
        result = self.rental.stop()
        self.assertTrue(result["chargeFinal"])
        self.assertEqual(result["chargedMinor"], 13)             # 600 s at 76 cents an hour, rounded up
        self.assertFalse(self.session_file().exists())
        self.assertEqual(self.statuses(), ["TERMINATED"])

    def test_failed_provisioning_raises(self):
        self.fake.fail_provisioning = True
        self.rental.start(self.offer, 150)
        with self.assertRaises(RentalError):
            self.rental.wait_active()

    def test_second_start_is_refused_while_a_session_exists(self):
        self.rental.start(self.offer, 150)
        with self.assertRaises(RentalError):
            Rental(self.api, "unsloth", sleep=self.console.sleep).start(self.offer, 150)
        self.assertEqual(len(self.fake.rentals), 1)

    def test_stop_from_a_new_process_finds_the_saved_session(self):
        self.rental.start(self.offer, 150)
        other = Rental(self.api, "unsloth", sleep=self.console.sleep)
        self.assertTrue(other.stop()["chargeFinal"])
        self.assertEqual(self.statuses(), ["TERMINATED"])

    def test_stop_keeps_trying_until_ukiyo_accepts(self):
        self.rental.start(self.offer, 150)
        self.fake.fail_next("terminate", 503, "UNAVAILABLE")
        self.rental.stop()
        self.assertEqual(self.fake.counts["terminate"], 2)
        self.assertEqual(self.statuses(), ["TERMINATED"])

    def test_stop_reports_the_cap(self):
        self.rental.start(self.offer, 20)
        self.rental.wait_active()
        self.fake.advance(7200)
        result = self.rental.stop()
        self.assertEqual((result["chargedMinor"], result["reason"]), (20, "order_limit_reached"))

    def test_stop_with_nothing_saved_does_nothing(self):
        self.assertIsNone(self.rental.stop())
        self.assertEqual(self.fake.counts.get("terminate", 0), 0)


if __name__ == "__main__":
    unittest.main()
