"""Persist the exact RGB input and associated inspection evidence."""
import json
import hashlib
from pathlib import Path
from uuid import uuid4
from PIL import Image
import numpy as np


def save_capture(directory, image, metadata, source_image=None, depth_evidence=None):
    folder=Path(directory).expanduser();folder.mkdir(parents=True,exist_ok=True)
    base=folder/f"{metadata['image_stamp_ns']}_{uuid4().hex}"
    rgb=np.asarray(image)
    Image.fromarray(rgb).save(base.with_suffix('.png'))
    record=dict(metadata,image_path=str(base.with_suffix('.png')),status='captured')
    if source_image is not None:
        source_path=base.with_name(base.name+'_source').with_suffix('.png')
        Image.fromarray(np.asarray(source_image)).save(source_path)
        record['source_image_path']=str(source_path)
    if depth_evidence is not None:
        # Save the exact metric depth/calibration/TF consumed by this query.
        # An event-adjacent sensor snapshot cannot reproduce these inputs.
        evidence_path=base.with_name(base.name+'_depth').with_suffix('.npz')
        np.savez_compressed(evidence_path, **depth_evidence)
        record['registered_depth_evidence']=dict(path=str(evidence_path), units='metres',
            sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
            note='Exact registered depth and measured transform used for this capture; not completion evidence alone')
    base.with_suffix('.json').write_text(json.dumps(record,indent=2))
    return base,record


def finish_capture(capture, answer=None, error=None):
    base,record=capture
    record.update(answer=answer,error=error,status='failed' if error else 'answered')
    base.with_suffix('.json').write_text(json.dumps(record,indent=2))
