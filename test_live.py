import unittest,os,runpy,getpass
class Live(unittest.TestCase):
    @unittest.skipUnless(os.getenv('TUGRAPH_URI'),'set TUGRAPH_URI')
    def test_read(self):
        os.environ['TUGRAPH_PASSWORD']=getpass.getpass('Bolt password: ')
        runpy.run_path('scripts/run_tugraph_queries.py')
