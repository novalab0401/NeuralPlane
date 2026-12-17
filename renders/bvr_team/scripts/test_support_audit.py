"""Run with python renders/bvr_team/scripts/test_support_audit.py."""
import unittest
from unittest.mock import patch

import torch

import check_support as audit


class SupportAuditTest(unittest.TestCase):
    def test_timeout_preserves_first_episode(self):
        with patch.multiple(audit, N=4, STEPS=2, DEV='cpu'), patch.dict(audit.BASE, max_time=0.5):
            args = next(iter(audit.CONDS.values()))
            initial, data = audit.run(*args)
            again, repeated = audit.run(*args)
            self.assertTrue(torch.equal(initial, again))
            for key, value in data.items():
                self.assertTrue(torch.equal(value, repeated[key]), key)
            self.assertTrue(data['reset'].all())
            self.assertTrue((data['last_status'] == audit.MissileModel.INACTIVE).all())
            self.assertTrue((data['status'] == audit.MissileModel.LAUNCHED).all())
            with patch.object(audit, 'STEPS', 1):
                _, first = audit.run(*args)
            self.assertTrue((data['ticks'] > 0).all())
            self.assertTrue(torch.equal(first['ticks'], data['ticks']))


if __name__ == '__main__':
    unittest.main()
