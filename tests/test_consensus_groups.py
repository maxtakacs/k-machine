from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from k_machine.odds.consensus_groups import (
    delete_consensus_group,
    load_saved_consensus_groups,
    save_consensus_group,
)


class ConsensusGroupPersistenceTests(unittest.TestCase):
    def test_save_and_delete_consensus_group(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "saved_consensus_groups.json"
            group = save_consensus_group("Favorites", ["active", "challenger"], path=path)

            loaded = load_saved_consensus_groups(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["name"], "Favorites")
            self.assertEqual(loaded[0]["spec_names"], ["active", "challenger"])

            deleted = delete_consensus_group(group["id"], path=path)
            self.assertTrue(deleted)
            self.assertEqual(load_saved_consensus_groups(path), [])

    def test_save_consensus_group_rejects_duplicate_names(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "saved_consensus_groups.json"
            save_consensus_group("Favorites", ["active", "challenger"], path=path)

            with self.assertRaisesRegex(ValueError, 'already exists'):
                save_consensus_group("favorites", ["active", "third_model"], path=path)


if __name__ == "__main__":
    unittest.main()
