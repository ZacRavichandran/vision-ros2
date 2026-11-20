"""Measured camera advice for an identifiable entity clipped by the RGB edge.

This supplies a bearing for another observation, never identity, visibility,
arrival, or permission to move. The next image needs ordinary verification.
"""
import math

import numpy as np


def _eligible(answer, grounding):
    return not (answer.get('verdict') != 'unknown'
                or answer.get('candidate_match') is not True
                or answer.get('localization_kind') != 'whole_object'
                or answer.get('feature_visibility') != 'partial'
                or answer.get('target_identity', {}).get('status') != 'supported'
                or answer.get('candidate_association') != 'one_identifiable_object'
                or grounding.get('identity_unverified')
                or grounding.get('candidate_localization', {}).get('supported') is not True)


def _clipped_mismatch_eligible(answer, grounding, model_answer):
    """User-approved exception (2026-11-17): break the clipped-object deadlock.

    A large whole object clipped by the image edge can fail candidate
    localization only because the small map patch covers a tiny fraction of
    its box. Centering is what would fix that, yet it previously required
    localization. Here the MODEL's own pre-override answer must report one
    identifiable whole object with supported identity and partial visibility,
    and localization must have failed only as a seed/box mismatch. The final
    verdict stays unknown and candidate_match stays false: this supplies a
    bearing for one more observation, never identity, approval or motion
    permission, and the next image is verified from scratch.
    """
    localization = grounding.get('candidate_localization') or {}
    return (isinstance(model_answer, dict)
            and answer.get('verdict') == 'unknown'
            and model_answer.get('localization_kind') == 'whole_object'
            and model_answer.get('feature_visibility') == 'partial'
            and (model_answer.get('target_identity') or {}).get('status') == 'supported'
            and model_answer.get('candidate_association') == 'one_identifiable_object'
            and not grounding.get('identity_unverified')
            and localization.get('supported') is False
            and localization.get('reason') == 'candidate_localization_mismatch')


def centering_hint(answer, grounding, candidate_mask, depth, intrinsics, rotation,
                   translation, capture_pose, *, world_frame, image_stamp_ns,
                   depth_stamp_ns, model_answer=None):
    """Return a measured point in the visible part of one horizontally clipped object."""
    try:
        exception = False
        if not _eligible(answer, grounding):
            if not _clipped_mismatch_eligible(answer, grounding, model_answer):
                return None
            exception = True
            answer = model_answer  # box geometry from the model's own answer
        if (type(image_stamp_ns) is not int or type(depth_stamp_ns) is not int
                or min(image_stamp_ns, depth_stamp_ns) <= 0
                or abs(image_stamp_ns-depth_stamp_ns) > 50_000_000
                or not world_frame or capture_pose.get('frame_id') != world_frame):
            return None
        body = np.asarray(capture_pose['position'], dtype=float)
        quat = np.asarray(capture_pose['quaternion_xyzw'], dtype=float)
        box = np.asarray(answer['target_bbox'], dtype=float)
        crop = grounding['bbox_xyxy']
        depth = np.asarray(depth)
        k = np.asarray(intrinsics, dtype=float).reshape(3, 3)
        r = np.asarray(rotation, dtype=float)
        t = np.asarray(translation, dtype=float)
        mask = np.asarray(candidate_mask, dtype=bool)
        if (body.shape != (3,) or quat.shape != (4,) or box.shape != (4,) or r.shape != (3, 3)
                or t.shape != (3,) or depth.ndim != 2
                or len(crop) != 4 or not all(type(v) is int for v in crop)
                or not all(np.isfinite(v).all() for v in (body, quat, box, k, r, t))
                or abs(np.linalg.norm(quat)-1.) > .02
                or k[0, 0] <= 0 or k[1, 1] <= 0
                or not np.allclose(k[2], [0, 0, 1], atol=1e-6)
                or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                or not math.isclose(float(np.linalg.det(r)), 1., abs_tol=1e-5)):
            return None
        left, top, right, bottom = crop
        h, w = depth.shape
        if (not 0 <= left < right <= w or not 0 <= top < bottom <= h
                or mask.shape != (bottom-top, right-left)
                or not 0 <= box[0] < box[2] <= 1
                or not 0 <= box[1] < box[3] <= 1):
            return None
        ch, cw = mask.shape
        x0, y0 = np.floor(box[:2] * [cw, ch]).astype(int)
        x1, y1 = np.ceil(box[2:] * [cw, ch]).astype(int)
        # An interior feature on a clipped parent is not camera-edge clipping.
        # Cropping the model image must not manufacture a sensor-edge event.
        clipped_left = x0 == 0 and left == 0
        clipped_right = x1 == cw and right == w
        if clipped_left == clipped_right or y0 <= 0 or y1 >= ch:
            return None
        selected = np.zeros_like(mask)
        selected[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        local_depth = depth[top:bottom, left:right]
        rows, cols = np.nonzero(selected & np.isfinite(local_depth) & (local_depth > 0))
        if len(rows) < 24:
            return None
        rays = np.linalg.solve(k, np.stack((cols+left, rows+top, np.ones_like(cols))))
        points = (r @ (rays * local_depth[rows, cols])).T + t
        point = np.median(points, axis=0)
        if not np.isfinite(point).all() or np.linalg.norm(point[:2]-body[:2]) < .5:
            return None
        qx, qy, qz, qw = quat
        body_yaw = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
        optical_forward = r[:, 2]
        if np.linalg.norm(optical_forward[:2]) < .5:
            return None
        offset = math.atan2(optical_forward[1], optical_forward[0])-body_yaw
        return dict(basis='registered_depth_horizontal_clipping', frame_id=world_frame,
                    image_stamp_ns=image_stamp_ns, depth_stamp_ns=depth_stamp_ns,
                    capture_body_xy=body[:2].tolist(), point_xyz=point.tolist(),
                    capture_body_yaw_rad=body_yaw,
                    camera_yaw_offset_rad=math.atan2(math.sin(offset), math.cos(offset)),
                    supported_pixels=len(rows), clipped_side='left' if clipped_left else 'right',
                    localization_unresolved=exception)
    except (KeyError, TypeError, ValueError, AttributeError, np.linalg.LinAlgError):
        return None
