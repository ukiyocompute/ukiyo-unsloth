import unittest

from helpers import Base, FAKE_PRIVATE_KEY

from ukiyo_unsloth.core.api import ApiError, UkiyoApi


class ApiTest(Base):
    def setUp(self):
        super().setUp()
        self.login()
        self.api = UkiyoApi(self.server.url, self.account["token"])

    def rent(self, idem="k1", **changes):
        args = dict(gpu_model="RTX4090", gpu_count=1, max_hourly_price_minor=76, budget_minor=100)
        args.update(changes)
        return self.api.rent(idem, **args)

    def test_public_reads_send_no_token(self):
        self.assertEqual(self.api.terms()["version"], "2026-10-10")
        self.assertEqual(len(self.api.offers()), 3)
        self.assertEqual(self.fake.auth_headers, [])

    def test_account_reads(self):
        self.assertEqual(self.api.me()["key"]["id"], self.account["keyId"])
        self.assertEqual(self.api.balance()["availableMinor"], 500)

    def test_rent_sends_all_four_fields_and_the_key(self):
        self.rent()
        self.assertEqual(self.fake.bodies["rent"][-1], {"gpuModel": "RTX4090", "gpuCount": 1,
                                                        "maxHourlyPriceMinor": 76, "budgetMinor": 100})
        self.assertEqual(self.fake.keys_received("rent"), ["k1"])

    def test_same_key_returns_the_same_rental(self):
        first, second = self.rent(), self.rent()
        self.assertEqual(first["rentalId"], second["rentalId"])
        self.assertEqual(len(self.fake.rentals), 1)

    def test_bodyless_post_claims_no_content_type(self):
        rental = self.rent()
        self.fake.advance(60)
        self.api.reveal(rental["deploymentId"])
        self.api.terminate(rental["rentalId"])
        self.assertEqual(self.fake.content_types["reveal"], [None])
        self.assertEqual(self.fake.content_types["terminate"], [None])

    def test_reveal_returns_the_key_and_repr_hides_the_token(self):
        rental = self.rent()
        self.fake.advance(60)
        self.assertEqual(self.api.reveal(rental["deploymentId"])["privateKey"], FAKE_PRIVATE_KEY)
        self.assertNotIn(self.account["token"], repr(self.api))

    def test_refusal_carries_ukiyos_code_and_message(self):
        with self.assertRaises(ApiError) as caught:
            self.rent(max_hourly_price_minor=10)
        self.assertEqual((caught.exception.status, caught.exception.code), (422, "NO_SAFE_OFFER"))
        self.assertIn("within hourly ceiling 10 cents", caught.exception.message)

    def test_redirect_is_refused_and_not_followed(self):
        self.fake.redirect_next("balance", "https://example.invalid/steal")
        with self.assertRaises(ApiError) as caught:
            self.api.balance()
        self.assertEqual(caught.exception.code, "REDIRECT_REFUSED")

    def test_no_answer_is_a_network_error(self):
        self.fake.drop_next("balance")
        with self.assertRaises(ApiError) as caught:
            self.api.balance()
        self.assertEqual(caught.exception.code, "NETWORK_ERROR")

    def test_without_a_token_nothing_is_sent(self):
        with self.assertRaises(ApiError) as caught:
            UkiyoApi(self.server.url).balance()
        self.assertEqual(caught.exception.code, "UNAUTHENTICATED")
        self.assertEqual(self.fake.counts.get("balance", 0), 0)

    def test_plain_http_is_refused_off_loopback(self):
        with self.assertRaises(ValueError):
            UkiyoApi("http://example.com")


if __name__ == "__main__":
    unittest.main()
