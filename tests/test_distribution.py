from pathlib import Path
import sys,unittest,tempfile,json,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'release_tools'))
import assets,launcher
from unittest.mock import patch
class DistributionTests(unittest.TestCase):
 def test_escape_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):assets.safe(Path(d),'../escape')
 def test_corruption_detected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'a').write_bytes(b'correct');(p/'RUNTIME_ARTIFACT_MANIFEST.json').write_text(json.dumps({'files':[{'path':'a','bytes':7,'sha256':assets.sha(p/'a')}]}));self.assertEqual(assets.verify(p),[]);(p/'a').write_bytes(b'changed');self.assertEqual(assets.verify(p),['a'])
 def test_no_overwrite(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);s=p/'s';t=p/'t';s.mkdir();t.mkdir();(s/'a').write_bytes(b'good');(t/'a').write_bytes(b'bad!');(t/'RUNTIME_ARTIFACT_MANIFEST.json').write_text(json.dumps({'files':[{'path':'a','bytes':4,'sha256':assets.sha(s/'a')}]}))
   with self.assertRaises(ValueError):assets.prepare(s,t)
   self.assertEqual((t/'a').read_bytes(),b'bad!')
 def test_python_egress_denied(self):
  code="import sys,tempfile;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from offline import install;install(Path(tempfile.mkdtemp()));import socket;socket.create_connection(('example.com',443),timeout=1)"
  p=subprocess.run([sys.executable,'-I','-c',code,str(ROOT/'release_tools')],capture_output=True,text=True);self.assertNotEqual(p.returncode,0);self.assertIn('offline_egress_denied',p.stderr)
 def test_node_egress_denied(self):
  p=subprocess.run(['node','-e',"require(process.argv[1]);require('node:net').connect({host:'example.com',port:443})",str(ROOT/'release_tools/offline-node.cjs')],capture_output=True,text=True);self.assertNotEqual(p.returncode,0);self.assertIn('offline_egress_denied',p.stderr)
 def test_research_guard(self):
  code="import sys,tempfile;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from offline import install;r=Path(tempfile.mkdtemp());s=r/'secret';s.mkdir();(s/'a').write_text('canary');t=r/'release';t.mkdir();install(t,s);(s/'a').read_text()"
  p=subprocess.run([sys.executable,'-I','-c',code,str(ROOT/'release_tools')],capture_output=True,text=True);self.assertNotEqual(p.returncode,0);self.assertIn('verification_research_read_denied',p.stderr)
 def test_current_launcher_rejects_nonisolated_environment(self):
  with patch.object(launcher.sys,'prefix',launcher.sys.base_prefix),self.assertRaises(RuntimeError):launcher.check(ROOT)
 def test_current_launcher_rejects_missing_prerequisites(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'pyvenv.cfg').write_text('include-system-site-packages = false')
   with patch.object(launcher.sys,'prefix',d),self.assertRaisesRegex(RuntimeError,'Required release file'):launcher.check(p)
 def test_current_launcher_rejects_busy_port_without_mutation(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'pyvenv.cfg').write_text('include-system-site-packages = false')
   for rel in ['Truth-Guardian-Frontend/node_modules/next/dist/bin/next','Truth-Guardian-Frontend/.next/BUILD_ID','wp3_6/model_manifest.json','wp3_6/final_model_config.json']:
    q=p/rel;q.parent.mkdir(parents=True,exist_ok=True);q.write_text('test-only')
   (p/'RUNTIME_ARTIFACT_MANIFEST.json').write_text('{"files":[]}')
   with patch.object(launcher.sys,'prefix',d),patch('launcher.socket.socket.connect_ex',return_value=0),self.assertRaisesRegex(RuntimeError,'occupied'):launcher.check(p)
if __name__=='__main__':unittest.main(verbosity=2)
