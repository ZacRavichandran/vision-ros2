"""Refresh a dispatched vehicle reference through measured, same-track evidence.

The fresh inspection image must still pass select_instance's unchanged support,
appearance and geometry checks. A track ID alone never associates an image.
"""
from collections import deque
from copy import deepcopy

import numpy as np

from .vehicle_instances import InstanceConfig, association_score


class InstanceReferenceHistory:
    def __init__(self, capacity=256, config=InstanceConfig()):
        self.records = deque(maxlen=capacity)
        self.config = config
        self.frame_id = self.session = None
        self.last_stamp = -1

    @staticmethod
    def _valid_record(item, session, stamp):
        points = np.asarray(item.get('points'), dtype=float)
        features = np.asarray(item.get('appearance'), dtype=float)
        count = item.get('observations')
        identity = item.get('id')
        keys = np.asarray(item.get('keypoints', []), dtype=float)
        descriptors = np.asarray(item.get('descriptors', []), dtype=float)
        return (isinstance(identity, str) and identity.startswith(session + ':')
                and len(identity) > len(session) + 1
                and item.get('stamp_ns') == stamp
                and isinstance(count, int) and not isinstance(count, bool) and count > 0
                and isinstance(item.get('confirmed'), bool)
                and item.get('label') in ('car', 'truck', 'bus')
                and points.ndim == 2 and points.shape[1] == 3 and 12 <= len(points) <= 1024
                and np.isfinite(points).all()
                and features.shape == (192,) and np.isfinite(features).all()
                and np.linalg.norm(features) > 0
                and (keys.size == descriptors.size == 0 or
                     (keys.ndim == 2 and keys.shape[1] == 2 and len(keys) <= 192
                      and descriptors.shape == (len(keys), 32)
                      and np.isfinite(keys).all() and np.isfinite(descriptors).all()
                      and np.all((descriptors >= 0) & (descriptors <= 255)))))

    def observe(self, message, now_ns):
        """Accept only bounded, current publications from one tracker session."""
        stamp, session, frame = (message.get(key) for key in
                                  ('stamp_ns', 'tracker_session', 'frame_id'))
        items = message.get('instances')
        if (message.get('schema') != 'bridge_vehicle_instances_v1'
                or not isinstance(stamp, int) or isinstance(stamp, bool)
                or stamp <= 0 or not 0 <= now_ns - stamp <= 3_000_000_000
                or not isinstance(session, str) or not session
                or not isinstance(frame, str) or not frame
                or not isinstance(items, list) or len(items) > self.config.capacity):
            raise ValueError('Invalid/stale vehicle reference publication')
        if any(not self._valid_record(item, session, stamp) for item in items):
            raise ValueError('Malformed vehicle reference')
        if len({item['id'] for item in items}) != len(items):
            raise ValueError('Duplicate vehicle identity')
        if (frame, session) != (self.frame_id, self.session):
            self.records.clear()
            self.last_stamp = -1
            self.frame_id, self.session = frame, session
        if stamp <= self.last_stamp:
            return False
        self.last_stamp = stamp
        while self.records and stamp - self.records[0]['stamp_ns'] > self.config.ttl_s * 1e9:
            self.records.popleft()
        self.records.extend(deepcopy(item) for item in items
                            if item['confirmed'] and item['observations'] >= self.config.minimum_observations)
        return True

    def refresh(self, spec, image_stamp_ns):
        """Follow every received confirmed update from the dispatch descriptor.

        Observation counts must advance one at a time: dropped publications,
        ID resets and unproven intermediate associations cannot authorize a
        refresh. Temporary occlusion follows the producer's existing track TTL;
        this is association across observations, not uninterrupted visibility.
        The caller must independently associate the fresh capture afterward.
        """
        original = spec.get('visual_instance')
        diagnostic = dict(status='unchanged', reason='no_track_reference')
        if not original:
            return spec, diagnostic
        if (spec.get('frame_id') != self.frame_id
                or original.get('id') != spec.get('visual_instance_id')
                or not self.session
                or not self._valid_record(original, self.session, original.get('stamp_ns'))
                or original.get('confirmed') is not True
                or original['observations'] < self.config.minimum_observations):
            diagnostic['reason'] = 'track_frame_session_or_anchor_mismatch'
            return spec, diagnostic
        anchor_stamp = original['stamp_ns']
        if not isinstance(anchor_stamp, int) or not 0 < anchor_stamp <= image_stamp_ns:
            diagnostic['reason'] = 'invalid_anchor_stamp'
            return spec, diagnostic
        previous, links = original, []
        for record in self.records:
            if (record['id'] != original['id'] or record['stamp_ns'] <= anchor_stamp
                    or record['stamp_ns'] > image_stamp_ns):
                continue
            gap = record['stamp_ns'] - previous['stamp_ns']
            score = association_score(record, previous, self.config)
            if (record['observations'] != previous['observations'] + 1
                    or not 0 < gap <= self.config.ttl_s * 1e9
                    or score is None):
                diagnostic.update(reason='unproven_association_chain',
                    previous_observations=previous['observations'],
                    received_observations=record['observations'],
                    received_stamp_ns=record['stamp_ns'], association_score=score)
                return spec, diagnostic
            previous = record
            links.append(dict(stamp_ns=record['stamp_ns'], observations=record['observations'],
                              association_score=score))
        age = image_stamp_ns - previous['stamp_ns']
        if not links or not 0 <= age <= self.config.ttl_s * 1e9:
            diagnostic['reason'] = 'no_newer_reference_within_track_ttl'
            return spec, diagnostic
        updated = dict(spec, visual_instance=deepcopy(previous))
        return updated, dict(status='refreshed', method='validated_same_track_associations',
            visual_instance_id=original['id'], anchor_stamp_ns=anchor_stamp,
            reference_stamp_ns=previous['stamp_ns'], reference_age_s=age / 1e9,
            anchor_observations=original['observations'],
            reference_observations=previous['observations'], association_steps=len(links),
            association_chain=links,
            capture_association_required=True)
