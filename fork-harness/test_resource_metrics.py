"""Optional export only; never disclose raw fields or disable safety checks."""

import json
from pathlib import Path
import runpy
import unittest


class ReceiptTests(unittest.TestCase):
    def test_select_groups_and_unknowns(self):
        tool = runpy.run_path(str(Path(__file__).with_name("resource-metrics.py")))
        record = {
            "attempt_id": "123:1",
            "workflow_head_sha": "a" * 40,
            "conclusion": "success",
            "request_mode": "v5e1-public",
            "metrics": {
                "account_net_debit_cu": 0,
                "actual_billed_compute_units": None,
                "private_balance": "PRIVATE-TEST-TOKEN",
                "public_phase_seconds": {
                    "provision": 4.2,
                    "execution": None,
                    "release": 0.9,
                },
                "training_tokens": 1000,
                "training_seconds": 2,
                "completed_optimizer_updates": 5,
            },
            "timing": {"job_wall_seconds": {"colab": 30}},
            "allocation": {"release_status": "verified"},
        }
        export = tool["select_metrics"]
        result = export(record, ("cost", "efficiency"))
        self.assertEqual(
            set(result),
            {"attempt_id", "source_sha", "conclusion", "cost", "efficiency"},
        )
        self.assertEqual(result["cost"]["account_net_debit_cu"], 0)
        self.assertIsNone(result["cost"]["actual_billed_compute_units"])
        self.assertEqual(result["efficiency"]["tokens_per_second"], 500)
        self.assertIsNone(result["efficiency"]["billed_cu_per_million_tokens"])
        self.assertNotIn("PRIVATE-TEST-TOKEN", json.dumps(result))
        self.assertNotIn("cost", export(record, ()))
        self.assertIsNone(
            export(record, ("utilization",))["utilization"][
                "accelerator_active_percent"
            ]
        )
        record["metrics"]["training_tokens"] = 0
        record["metrics"]["training_seconds"] = float("nan")
        self.assertIsNone(
            export(record, ("efficiency",))["efficiency"]["tokens_per_second"]
        )
        with self.assertRaises(ValueError):
            export(record, ("private_balance",))


if __name__ == "__main__":
    unittest.main()
