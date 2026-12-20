import unittest
from types import SimpleNamespace
from unittest.mock import patch
import eci_plan as ep
import registry as R


class PunjabPlanner(unittest.TestCase):
    def plan(self, text_ready=True, code="S19"):
        state = R.state(code)
        projects = R.projects(code)
        hint = R.roll_id(code, state["hint_roll"])
        args = SimpleNamespace(parts="", include_partial=False, nohint=False)
        rows = []
        with patch.object(ep, "fetched", return_value={"keys": {"1": "part.pdf"}}), \
                patch.object(ep, "all_keys", return_value=set()), \
                patch.object(ep, "requested", return_value=True), \
                patch.object(ep, "done_keys", return_value={hint + "/1"} if text_ready else set()), \
                patch.object(ep, "seed", side_effect=lambda project, items, stage: rows.extend(items)):
            ep.plan_ocr(None, code, state, projects, [1], args)
        return {r["key"]: r["payload"] for r in rows}

    def test_no_punjab_items_before_text(self):
        self.assertEqual(self.plan(False), {})

    def test_all_groups_use_ac_hints(self):
        items = self.plan()
        self.assertEqual(set(items), {"S19/1/1", "S19/S19-2024-GEN-FIR/1/1", "S19/S19-2025-SSR/1/1"})
        for p in items.values():
            self.assertEqual(p["hints"], "eci-s19-text/hints/S19-2027-DR/1.jsonl.gz")
        pair = items["S19/S19-2025-SSR/1/1"]
        self.assertEqual(set(pair["keys"]), {"S19-2025-DR", "S19-2025-FIR"})

    def test_uttarakhand_forms_still_hint_free(self):
        self.assertIsNone(self.plan(False, "S28")["S28/S28-2025-SSR/1/1"]["hints"])


    def test_nohint_rejected_before_queue_writes(self):
        with patch.object(ep, "all_keys", return_value=set()), patch.object(ep, "done_keys", return_value=set()), self.assertRaisesRegex(ValueError, "hints"):
            ep.plan_ocr(None, "S19", R.state("S19"), R.projects("S19"), [],
                        SimpleNamespace(parts="", include_partial=False, nohint=True))


    def test_worker_accepts_version_and_set_of_each_planned_item(self):
        import hi_common as H
        for row in self.plan().values():
            self.assertEqual(H.payload_version(row), 3)
            self.assertEqual(H.choose_set(row, {})[0], "panH4")

    def test_ocr_paths_match_state_parquet_reader(self):
        import ocr_any_task as worker
        import hi_common as H
        for item in self.plan().values():
            with self.subTest(group=item.get("roll_group")):
                self.assertEqual(worker.output_base(item),
                                 H.ocr_base("S19", 1, item.get("roll_group")))
        self.assertEqual(worker.output_base(dict(state="S10", ac=60, lang="ENG")), "ocr/S10/ENG/60")
        self.assertEqual(worker.output_base(dict(state="S19", ac=1, lang="PAN")), "ocr/S19/PAN/1")

