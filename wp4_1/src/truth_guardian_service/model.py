"""Persistent orchestration of the immutable WP3.6 scientific policy.

All six neural networks/tokenizers are loaded once, lazily on the single worker.
Only one network resides on CUDA at a time; original device precision is retained.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from .schemas import AnalysisResult, Components, Warning, localized_spans, THRESHOLD

# Release trust roots: preserve the approved JSON bytes, including line endings.
TRUSTED_MANIFEST_SHA256 = 'e390b8f53e7126f92e6f94c3469c41df24bf3eceb448d9930371702208c2afed'
TRUSTED_CONFIG_SHA256 = 'd0cc28117e1688c0fb40b75b436c1e8600e94eb5e0829e7451d2b2c4b68c8edb'

class ModelFailure(Exception):
    def __init__(self, code='inference_failed'):
        self.code = code
        super().__init__(code)

def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

class FrozenModel:
    def __init__(self, settings):
        self.settings = settings
        self.root = settings.root.resolve()
        self.networks = {}
        self.active = None
        self.loads = {}
        self.initialized = False
        self.device = settings.device

    def initialize(self):
        os.environ.update(USE_TF='0', HF_HUB_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
        from filelock import FileLock, Timeout
        lock_path = self.root / 'wp4_1/runtime/inference.lock'
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(lock_path)
        try:
            self.lock.acquire(timeout=0)
        except Timeout:
            raise ModelFailure('model_already_in_use') from None
        import torch
        self.torch = torch
        torch.set_num_threads(4)
        if self.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if self.device == 'cuda' and not torch.cuda.is_available():
            raise ModelFailure('device_unavailable')
        root = self.root
        manifest_path = root / 'wp3_6/model_manifest.json'
        try:
            if file_hash(manifest_path) != TRUSTED_MANIFEST_SHA256:
                raise ModelFailure('artifact_integrity')
            manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
            config_path = root / 'wp3_6/final_model_config.json'
            if file_hash(config_path) != TRUSTED_CONFIG_SHA256:
                raise ModelFailure('policy_mismatch')
            config = json.loads(config_path.read_text(encoding='utf-8-sig'))
            if config['threshold'] != THRESHOLD or config['components'] != {'lettuce_large': .5, 'clean_hybrid': .5} or config['comparison'] != '>=' or config['fusion_calibration'] != 'none':
                raise ModelFailure('policy_mismatch')
            for rel, expected in manifest['verified_files'].items():
                path = (root / rel.replace('\\', '/')).resolve()
                if not path.is_relative_to(root):
                    raise ModelFailure('artifact_integrity')
                if file_hash(path) != expected:
                    raise ModelFailure('artifact_integrity')
            self.policy_sha256 = file_hash(config_path)
        except ModelFailure:
            raise
        except (OSError, KeyError, ValueError):
            raise ModelFailure('artifact_missing_or_invalid') from None
        sys.path[:0] = [str(root / p) for p in ['wp3_4/src', 'wp3_1/src', 'wp3_2/src', 'wp3_handoff/src']]
        from truth_guardian_wp34.engine import Engine
        from truth_guardian_wp34.learning import specialized_features, calibrated
        from truth_guardian_wp34.verification import features
        from truth_guardian_wp3.preparation import prepare_once
        from truth_guardian_wp3.integrity import verify_runtime, verify_models
        from truth_guardian_wp3.scoring import assess
        from truth_guardian_wp3.runtime import schema_validate
        from truth_guardian_wp32.features import extract
        from unified import LocalEngine, configure_tokenizer
        from pipeline import build_pairs
        import joblib
        configure_tokenizer()
        os.environ['HF_HOME'] = str(root / 'wp4_1/runtime/huggingface')
        # Keep the upstream normal batching/math path, but prohibit its implicit
        # CPU recovery on CUDA OOM before any CPU predictions are computed.
        class NoDeviceFallbackEngine(LocalEngine):
            @property
            def device(self):
                return self._fixed_device

            @device.setter
            def device(self, value):
                if hasattr(self, '_fixed_device') and value != self._fixed_device:
                    raise ModelFailure('device_out_of_memory')
                self._fixed_device = value

        self.Engine, self.LocalEngine = Engine, NoDeviceFallbackEngine
        self.specialized_features, self.calibrated, self.typed_features = specialized_features, calibrated, features
        self.prepare_once, self.assess, self.schema_validate = prepare_once, assess, schema_validate
        self.extract, self.build_pairs = extract, build_pairs
        verify_runtime()
        self.baseline_config = json.loads((root / 'wp3_1/configs/production.v1.json').read_text())
        self.registry = verify_models(self.baseline_config['models'])
        self.baseline_cal = json.loads((root / 'wp3_1/artifacts/calibrator.v1.json').read_text()) if self.baseline_config['calibrator'] else None
        policies = json.loads((root / 'wp3_4/configs/policies.v1.json').read_text())
        self.hybrid_policy, self.lettuce_policy = policies['clean_hybrid'], policies['lettuce_large']
        # Already hash-verified immutable local joblib artifacts; never request paths.
        self.classifier = joblib.load(root / 'wp3_4' / self.hybrid_policy['classifier_file'])
        self.hybrid_cal = joblib.load(root / 'wp3_4' / self.hybrid_policy['calibrator_file'])
        self.lettuce_cal = joblib.load(root / 'wp3_4' / self.lettuce_policy['calibrator_file'])
        self.initialized = True

    def activate(self, name):
        if self.active != name and self.active is not None:
            self.networks[self.active].model.to('cpu')
            if self.device == 'cuda':
                self.torch.cuda.empty_cache()
        if name not in self.networks:
            if name in ['enhanced_base', 'enhanced_large']:
                network = self.LocalEngine(name, device=self.device, batch_size=4)
            else:
                kind = 'trained/' + name if name.startswith('final_') else name
                network = self.Engine(self.root / 'wp3_4', kind, device=self.device)
            self.networks[name] = network
            self.loads[name] = self.loads.get(name, 0) + 1
        elif self.active != name:
            self.networks[name].model.to(self.device)
        self.active = name
        return self.networks[name]

    def analyze(self, request, analysis_id):
        import numpy as np
        start = time.perf_counter()
        if not request.context().strip():
            return AnalysisResult(analysis_id=analysis_id, status='abstained', label='insufficient_evidence', decision=None, original_response=request.response, abstention_reasons=['missing_evidence'], duration_seconds=time.perf_counter()-start, device=self.device, policy_sha256=self.policy_sha256)
        outputs = {}
        for name in ['final_response', 'final_token', 'final_multitask']:
            outputs[name] = self.activate(name).predict(request.question, request.context(), request.response)
            if outputs[name]['status'] != 'ok' or outputs[name]['raw_score'] is None:
                raise ModelFailure('component_unavailable')
        features = {**self.specialized_features(outputs), **self.typed_features(request.response, request.context())}
        prepared = self.prepare_once(request.question, request.response, request.documents(), analysis_id)
        pairs = self.build_pairs(prepared)
        predictions = {}
        for name in self.baseline_config['models']:
            engine = self.activate(name)
            predictions[name] = engine.infer(pairs)
            if engine.device != self.device:
                # The historical NLI implementation can recover to CPU internally.
                # Service acceptance forbids silently exposing those predictions.
                raise ModelFailure('unexpected_device_fallback')
        legacy = self.assess(analysis_id, request.response, prepared['claims'], pairs, predictions, prepared['n_chunks'], self.baseline_config, self.registry, self.baseline_cal)
        self.schema_validate(legacy)
        features.update({'nli_' + k: v for k, v in self.extract(prepared, predictions).items()})
        raw_hybrid = float(self.classifier.predict_proba(np.array([[features[c] for c in self.hybrid_policy['feature_columns']]], float))[0, 1])
        hybrid = float(self.calibrated([raw_hybrid], self.hybrid_cal)[0])
        localized = self.activate('lettuce_large').predict(request.question, request.context(), request.response)
        if localized['status'] != 'ok' or localized['raw_score'] is None:
            raise ModelFailure('component_unavailable')
        lettuce = float(self.calibrated([localized['raw_score']], self.lettuce_cal)[0])
        score = .5 * lettuce + .5 * hybrid
        warnings = [Warning(code='exposure_limitation', message='Historical evaluation is exposure affected; independent human-verified generalization is unestablished.')]
        if any(o.get('start') is None or o.get('end') is None for c in legacy['claims'] for e in c.get('evidence', []) for o in e.get('source_offsets', [])):
            warnings.append(Warning(code='evidence_offsets_unavailable', message='Some supplied structured evidence has field paths but no exact document character offsets. No offsets were invented.'))
        if legacy.get('warnings'):
            warnings.append(Warning(code='legacy_analysis_warning', message='Evidence analysis reported limitations; inspect claim-level coverage.'))
        partial = legacy['analysis_status'] != 'complete'
        return AnalysisResult(analysis_id=analysis_id, status='partial' if partial else 'completed', label='hallucination_detected' if score >= THRESHOLD else 'hallucination_not_detected', decision=int(score >= THRESHOLD), score=score, original_response=request.response, component_scores=Components(lettuce_large=lettuce, clean_hybrid=hybrid), spans=localized_spans(request.response, localized['spans']), claims=legacy['claims'], evidence=[{'doc_id': d['doc_id'], 'sha256': hashlib.sha256(d['text'].encode()).hexdigest()} for d in request.documents()], warnings=warnings, abstention_reasons=legacy.get('abstention_reasons', []), duration_seconds=time.perf_counter()-start, device=self.device, policy_sha256=self.policy_sha256)

    def close(self):
        for network in self.networks.values():
            network.model.to('cpu')
        self.networks.clear()
        self.active = None
        if hasattr(self, 'torch') and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        if hasattr(self, 'lock') and self.lock.is_locked:
            self.lock.release()
