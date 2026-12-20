import unittest
from copy import deepcopy
from unittest.mock import patch

import registry as R
import completeness as C


class Reconcile(unittest.TestCase):
    def setUp(self):
        self.entries = []
        self.index = {}
        self.actual = set()
        self.code = 'S19'
        for name in R.state('S19')['run_rolls']:
            stage = R.fetch_stage('S19', name)
            project = R.projects('S19')[stage]
            rid = R.roll_id('S19', name)
            for ac in range(1, 118):
                key = f'{rid}/{ac}'
                self.entries.append((stage, key, 'done'))
                obj = f'{project}/pdf/{key}/sample.pdf'
                self.actual.add(obj)
                self.index[key] = dict(state='S19', roll=rid, ac=ac, listed=[1], stored=[1],
                                       missing=[], extra=[], errors={}, partial=False, keys={'1': obj})

    def run_audit(self, scope=None, proofs=frozenset()):
        return C.audit_s19(self.entries, lambda stage, key: self.index.get(key),
                           lambda keys: set(keys) & self.actual, scope, proofs)

    def test_all_keys_and_canary_scope(self):
        self.assertEqual(self.run_audit()['verified'], 819)
        self.assertEqual(self.run_audit([1])['verified'], 7)

    def test_duplicate_does_not_cover_missing(self):
        self.entries[-1] = self.entries[0]
        self.assertEqual(self.run_audit()['unresolved'], 2)

    def test_no_quiet_queue_shortcut(self):
        self.entries.clear()
        self.assertEqual(self.run_audit()['unresolved'], 819)

    def test_flags_and_storage(self):
        for i, field in enumerate(('partial', 'errors', 'missing', 'keys', 'listed', 'roll', 'stored')):
            key = self.entries[i][1]
            self.index[key][field] = dict(partial=True, errors={'1':'err'}, missing=[1], keys={},
                                          listed=[], roll='wrong', stored=[1,1])[field]
        self.actual.remove(self.index[self.entries[8][1]]['keys']['1'])
        self.index.pop(self.entries[9][1])
        self.assertEqual(self.run_audit()['unresolved'], 9)

    def test_interrupted_tail_needs_independent_evidence(self):
        key = self.entries[0][1]
        self.index[key].update(listed=[1,2,3], missing=[2,3])
        self.assertEqual(self.run_audit()['unresolved'], 1)
        self.assertEqual(self.run_audit(proofs={(key,2)})['unresolved'], 1)
        self.assertEqual(self.run_audit(proofs={(key,2),(key,3)})['unresolved'], 0)

    def test_wrong_object_and_wrong_ac(self):
        self.index[self.entries[0][1]]['keys'] = deepcopy(self.index[self.entries[1][1]]['keys'])
        self.index[self.entries[2][1]]['ac'] = 4
        self.assertEqual(self.run_audit()['unresolved'], 2)

    def test_empty_scope_never_passes(self):
        with self.assertRaises(ValueError):
            self.run_audit([])

