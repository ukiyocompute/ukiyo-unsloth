import json
import os
import unittest
from unittest import mock

from helpers import Base, ScriptedConsole

from ukiyo_unsloth import cli
from ukiyo_unsloth.unsloth import RUN_OUTPUTS, STUDIO_RESULTS


class TrainTest(Base):
    def setUp(self):
        super().setUp()
        self.login()
        self.config = self.work / "my config.yaml"
        self.config.write_text("model: unsloth/Llama-3.2-1B-Instruct\ntraining:\n  max_steps: 60\n")
        self.data = self.work / "rows; rm -rf.jsonl"
        self.data.write_text('{"text": "hello"}\n')
        (self.work / "secret.env").write_text("TOKEN=1")
        self.remote_options = {"sizes": {RUN_OUTPUTS: 2 * 1024 ** 2}}

    def run_train(self, *extra, interrupt_after=None):
        self.console = ScriptedConsole(self.fake, interrupt_after=interrupt_after)
        argv = ["train", str(self.config), "--cap", "1.50", "--results", str(self.work / "out"), *extra]
        return cli.main(argv, console=self.console, make_remote=self.make_remote)

    def test_success_uploads_runs_copies_then_ends(self):
        code = self.run_train("--data", str(self.data))
        self.assertEqual(code, 0)
        kinds = [entry[0] if entry[0] != "stream" else entry[1] for entry in self.log]
        self.assertEqual(kinds, ["install", "send", "send", "train", "size", "fetch"])
        self.assertEqual(self.calls("send"), [
            ("send", str(self.config), "/root/ukiyo-unsloth/run/config.yaml"),
            ("send", str(self.data), "/root/.unsloth/studio/assets/datasets/uploads/ukiyo-0.jsonl")])
        self.assertTrue(list((self.work / "out").glob("*/adapter_model.safetensors")))
        self.assertEqual(self.statuses(), ["TERMINATED"])
        self.assertIn("Final charge", self.console.text)
        self.assertEqual(self.console.asked, [])                    # no question: it finishes by itself

    def test_default_results_folder_is_unsloth_results_in_the_cwd(self):
        original = os.getcwd()
        os.chdir(self.work)
        try:
            self.console = ScriptedConsole(self.fake)
            argv = ["train", str(self.config), "--cap", "1.50"]
            self.assertEqual(cli.main(argv, console=self.console, make_remote=self.make_remote), 0)
        finally:
            os.chdir(original)
        copied = list((self.work / "unsloth-results").glob("*/adapter_model.safetensors"))
        self.assertEqual(len(copied), 1)
        self.assertEqual(copied[0].parent.parent, self.work / "unsloth-results")
        self.assertFalse((self.work / "unsloth-results" / "unsloth-results").exists())
        self.assertFalse((self.work / "01_REPOS").exists())

    def test_output_folder_is_inside_unsloths_own_outputs_folder(self):
        self.assertEqual(RUN_OUTPUTS, STUDIO_RESULTS[0] + "/ukiyo-run")
        self.run_train()
        self.assertEqual(self.calls("fetch")[0][1], RUN_OUTPUTS)

    def test_local_names_never_reach_a_remote_command(self):
        self.run_train("--data", str(self.data))
        _, _, argv, stdin, _ = self.calls("stream")[1]
        self.assertEqual(argv[3:], ["bash", "config.yaml", "ukiyo-0.jsonl"])
        self.assertIn("--output-dir ukiyo-run", argv[2])
        self.assertEqual(stdin, "\n")
        self.assertNotIn("rm -rf", json.dumps(argv))
        self.assertNotIn("my config", json.dumps(argv))

    def test_only_the_named_files_are_sent(self):
        self.run_train("--data", str(self.data))
        sent = {entry[1] for entry in self.calls("send")}
        self.assertEqual(sent, {str(self.config), str(self.data)})

    def test_results_are_copied_while_the_gpu_still_exists(self):
        seen = []
        make = self.make_remote
        def watching(access):
            remote = make(access)
            fetch = remote.fetch_folder
            remote.fetch_folder = lambda folder, destination: (seen.append(self.fake.counts.get("terminate", 0)), fetch(folder, destination))[1]
            return remote
        self.make_remote = watching
        self.run_train()
        self.assertEqual(seen, [0])
        self.assertEqual(self.fake.counts["terminate"], 1)

    def test_failed_training_gives_its_exit_code_copies_nothing_and_ends(self):
        self.remote_options["codes"] = {"train": 3}
        code = self.run_train()
        self.assertEqual(code, 3)
        self.assertEqual(self.calls("fetch"), [])
        self.assertEqual(self.statuses(), ["TERMINATED"])

    def test_failed_copy_is_an_error_and_the_rental_still_ends(self):
        self.remote_options["fail_fetch"] = True
        code = self.run_train()
        self.assertEqual(code, 1)
        self.assertIn("The results were not copied", self.console.text)
        self.assertEqual(self.statuses(), ["TERMINATED"])

    def test_ctrl_c_during_training_ends_the_rental(self):
        def interrupt(kind):
            if kind == "train":
                raise KeyboardInterrupt
        self.remote_options["on_stream"] = interrupt
        code = self.run_train()
        self.assertEqual(code, 130)
        self.assertEqual(self.statuses(), ["TERMINATED"])

    def test_bad_files_are_refused_before_anything_is_rented(self):
        for argv in (["train", str(self.work / "missing.yaml"), "--cap", "1"],
                     ["train", str(self.work / "secret.env"), "--cap", "1"],
                     ["train", str(self.config), "--cap", "1", "--data", str(self.work)],
                     ["train", str(self.config), "--cap", "1", "--data", str(self.work / "nope.jsonl")]):
            console = ScriptedConsole(self.fake)
            self.assertEqual(cli.main(argv, console=console, make_remote=self.make_remote), 1)
        self.assertEqual(self.fake.counts.get("rent", 0), 0)
        self.assertEqual(self.log, [])

    def test_hf_token_is_sent_on_stdin_only_when_asked_and_hidden(self):
        token = "hf_" + "a" * 30
        with mock.patch.dict(os.environ, {"HF_TOKEN": token}):
            self.run_train()
            self.assertEqual(self.calls("stream")[1][3], "\n")      # not asked for: not sent
            self.log.clear()
            self.remote_options["lines"] = {"train": ["using " + token]}
            self.run_train("--hf-token-from-env")
        _, _, argv, stdin, hide = self.calls("stream")[1]
        self.assertEqual((stdin, hide), (token + "\n", (token,)))
        self.assertNotIn(token, json.dumps(argv))
        self.assertNotIn(token, self.console.text)

    def test_missing_hf_token_is_refused_before_renting(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "bad token'; id"}):
            self.assertEqual(self.run_train("--hf-token-from-env"), 1)
        self.assertEqual(self.fake.counts.get("rent", 0), 0)


if __name__ == "__main__":
    unittest.main()
