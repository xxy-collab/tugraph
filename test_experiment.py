import unittest,runpy
class TestStudy(unittest.TestCase):
    def test_run(self):
        runpy.run_path("experiment.py")
