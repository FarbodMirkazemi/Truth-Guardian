import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'wp4_1/src'))
from truth_guardian_service.settings import Settings
class OriginTests(unittest.TestCase):
 def test_valid(self):
  self.assertEqual(Settings(cors_origins=['http://localhost:3000','http://127.0.0.1:3000']).cors_origins[0],'http://localhost:3000')
 def test_invalid(self):
  for value in ['http://localhost:3000.evil.test','http://localhost:3000@evil.test','http://localhost:3000/path','http://localhost:3000?x','http://localhost:999999','http://localhost']:
   with self.subTest(value=value),self.assertRaises(ValueError):Settings(cors_origins=[value])
class EvidenceOffsetTests(unittest.TestCase):
 def test_unknown_offsets_preserved_in_real_response_schema(self):
  import json
  from truth_guardian_service.schemas import AnalysisResult
  root=Path(__file__).resolve().parents[2]
  payload=json.loads((root/'wp4_1/reports/sample_response_cpu.json').read_text())
  offset=payload['claims'][0]['evidence'][0]['source_offsets'][0]
  offset.update(start=None,end=None,field_path='review_info[0].review_text')
  value=AnalysisResult.model_validate(payload).model_dump()
  self.assertIsNone(value['claims'][0]['evidence'][0]['source_offsets'][0]['start'])
  self.assertEqual(value['score'],payload['score'])
 def test_partially_missing_offsets_rejected(self):
  from truth_guardian_service.schemas import EvidenceOffset
  with self.assertRaises(ValueError):EvidenceOffset(evidence_id='e',source_id='s',start=1,end=None,field_path='x')
