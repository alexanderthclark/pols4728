"""Check the serialized tensors against the saved frozen checkpoint."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from model import NanoTabPFNModel

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'docs/nanotabpfn/data/nano-traces.json'
torch.set_num_threads(2)
data = json.loads(DATA.read_text())
checkpoint = torch.load(HERE / 'checkpoint.pt', map_location='cpu', weights_only=False)
model = NanoTabPFNModel(**checkpoint['config']).eval()
model.load_state_dict(checkpoint['state_dict'])
assert hashlib.sha256((HERE/'checkpoint.pt').read_bytes()).hexdigest() == data['meta']['checkpoint_sha256']
x = torch.tensor(data['context']['x'] + data['queries']['x'], dtype=torch.float32).unsqueeze(0)
report = {}
with torch.no_grad():
    for name, condition in data['conditions'].items():
        labels = torch.tensor(condition['labels'], dtype=torch.float32).reshape(1, 16, 1)
        prediction = model((x, labels), 16).softmax(-1)[0]
        stored = torch.tensor(condition['probabilities'])
        delta = float((prediction-stored).abs().max())
        assert delta < 1e-6
        assert len(condition['stages']) == 10
        max_rowsum = 0.
        for stage in condition['stages']:
            emb = np.array(stage['embeddings'])
            assert emb.shape == (20, 3, 96) and np.isfinite(emb).all()
            if 'attention' in stage:
                attention = stage['attention']
                weights = np.array(attention['weights'])
                values = np.array(attention['values'])
                if attention['kind'] == 'feature':
                    assert weights.shape == (20, 4, 3, 3)
                    assert values.shape == (20, 4, 3, 24)
                else:
                    assert weights.shape == (3, 4, 20, 16)
                    assert values.shape == (3, 4, 16, 24)
                assert np.isfinite(weights).all() and np.isfinite(values).all()
                assert (weights >= 0).all() and (weights <= 1).all()
                max_rowsum = max(max_rowsum, float(abs(weights.sum(-1)-1).max()))
        assert max_rowsum < 1e-5
        final = torch.tensor(condition['stages'][-1]['embeddings'])[16:, 2, :]
        decoded = model.decoder(final).softmax(-1)
        decoded_delta = float((decoded-stored).abs().max())
        assert decoded_delta < 2e-6
        # A query's output is unaffected by adding other query rows.
        one = torch.cat([x[:, :16], x[:, 16:17]], dim=1)
        one_prediction = model((one, labels), 16).softmax(-1)[0, 0]
        independent_delta = float((one_prediction-prediction[0]).abs().max())
        assert independent_delta < 2e-6
        report[name] = dict(serialized_probability_error=delta,
                           decoded_serialized_embedding_error=decoded_delta,
                           serialized_attention_rowsum_error=max_rowsum,
                           query_independence_error=independent_delta)
assert sum(data['conditions']['original']['labels']) == sum(data['conditions']['shuffled']['labels']) == 6
assert sum(data['conditions']['allzero']['labels']) == 0
assert np.array(data['conditions']['allzero']['probabilities']).shape == (4, 2)
report['export_sha256'] = hashlib.sha256(DATA.read_bytes()).hexdigest()
(HERE/'verification.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report, indent=2))
