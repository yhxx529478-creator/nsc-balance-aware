"""Check that documentation edits cannot conceal changed frozen score logic."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"))
from source_integrity import executable_ast

class SourceIntegrityTests(unittest.TestCase):
    """Protect the documentation-insensitive frozen-source comparison."""
    def test_documentation_changes_are_allowed(self):
        """Expanded docstrings and comments leave executable structure unchanged."""
        first='"""Old module description."""\ndef score(x):\n    """Old description."""\n    return x / 2\n'
        second='"""Expanded module description."""\ndef score(x):\n    """Describe inputs and outputs."""\n    # Numeric behavior remains unchanged.\n    return x / 2\n'
        self.assertEqual(executable_ast(first),executable_ast(second))

    def test_executable_changes_are_rejected(self):
        """A changed constant, operator or added branch changes the fingerprint."""
        reference="def score(x):\n    return x / 2\n"
        for changed in ("def score(x):\n    return x / 3\n",
                        "def score(x):\n    return x * 2\n",
                        "def score(x):\n    if x < 0: return 0\n    return x / 2\n"):
            self.assertNotEqual(executable_ast(reference),executable_ast(changed))

if __name__=="__main__":
    unittest.main(verbosity=2)
