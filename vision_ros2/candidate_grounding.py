"""Ground an inspection crop using measured registered depth, never guessed height."""
import json
import numpy as np


def candidate_rgb_crop(image, selected, padding_fraction=.1):
    """Preserve RGB for recognition; return measured support separately.

    Quality is measured before padding, without class-specific shape assumptions.
    """
    from scipy.ndimage import label
    selected = np.asarray(selected, dtype=bool)
    if selected.shape != image.shape[:2]:
        raise ValueError('Candidate mask and RGB dimensions disagree')
    rr, cc = np.nonzero(selected)
    if len(rr) < 24:
        raise ValueError('candidate_view_sparse: insufficient supported pixels')
    x0, x1, y0, y1 = int(cc.min()), int(cc.max())+1, int(rr.min()), int(rr.max())+1
    width, height = x1-x0, y1-y0
    if min(width, height) < 4:
        raise ValueError('candidate_view_too_small: reacquire closer view')
    support = selected[y0:y1, x0:x1]
    fraction = float(support.mean())
    if fraction < .15:
        raise ValueError('candidate_view_sparse: supported fraction below 0.15')
    components, _ = label(support, structure=np.ones((3, 3)))
    largest = int(np.bincount(components.ravel())[1:].max()) / len(rr)
    if largest < .5:
        raise ValueError('candidate_view_fragmented: no dominant support component')
    h, w = selected.shape
    clipped = x0 == 0 or y0 == 0 or x1 == w or y1 == h
    dx, dy = max(2, int(np.ceil(width*padding_fraction))), max(2, int(np.ceil(height*padding_fraction)))
    left, top, right, bottom = max(0,x0-dx), max(0,y0-dy), min(w,x1+dx), min(h,y1+dy)
    quality = dict(support_fraction=fraction, largest_component_fraction=largest,
        touches_image_edge=clipped, rgb_masked=False,
        candidate_bbox=[(x0-left)/(right-left), (y0-top)/(bottom-top),
                        (x1-left)/(right-left), (y1-top)/(bottom-top)])
    return (image[top:bottom,left:right].copy(), [left,top,right,bottom],
            selected[top:bottom,left:right].copy(), quality)


def synchronized_pair(frames, depths, maximum_delta_ns=50_000_000, accept_pair=None):
    """Newest RGB with a measured depth partner; never relax the timing bound."""
    for frame in sorted(frames, key=lambda f:f[1], reverse=True):
        if not depths:break
        depth=min(depths,key=lambda m:abs(m.header.stamp.sec*10**9+m.header.stamp.nanosec-frame[1]))
        if abs(depth.header.stamp.sec*10**9+depth.header.stamp.nanosec-frame[1])<=maximum_delta_ns:
            if accept_pair is not None and not accept_pair(frame, depth):
                continue
            return frame,depth
    raise ValueError('No synchronized registered RGB/depth pair with required capture-time transforms'
                     if accept_pair is not None else 'No synchronized registered RGB/depth pair')


def candidate_spec(query):
    line = next((x for x in query.splitlines() if x.startswith('CANDIDATE_JSON=')), None)
    if line is None:
        raise ValueError('Candidate support missing')
    spec = json.loads(line.split('=', 1)[1])
    if spec.get('candidate_kind', 'object') not in ('object', 'surface'):
        raise ValueError('Invalid candidate kind')
    if spec.get('candidate_kind') == 'surface' and (spec.get('vehicle_required') or spec.get('visual_instance')):
        raise ValueError('A free surface is not a vehicle instance')
    cells = np.asarray(spec['support_xy'], dtype=float)
    resolution = float(spec['resolution'])
    if (cells.ndim != 2 or cells.shape[1] != 2 or not 0 < len(cells) <= 4096
            or not np.isfinite(cells).all() or not np.isfinite(resolution) or resolution <= 0
            or not isinstance(spec.get('frame_id'), str) or not spec['frame_id']):
        raise ValueError('Invalid candidate support')
    return spec


def depth_array(msg):
    """Honor ROS row padding and endianness; only documented metric encodings."""
    if msg.encoding not in ('32FC1', '16UC1'):
        raise ValueError('Unsupported registered depth encoding')
    dtype = np.dtype('f4' if msg.encoding == '32FC1' else 'u2').newbyteorder('>' if msg.is_bigendian else '<')
    values = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=msg.data,
                        strides=(msg.step, dtype.itemsize)).astype(float)
    return values * (.001 if msg.encoding == '16UC1' else 1.)


def grounded_crop(image, depth, k, rotation, translation, spec, min_pixels=24, return_mask=False,
                  scene_context=False):
    """RGB crop around depth inside the candidate's horizontal support.

    This establishes map correspondence, not physical instance identity. Adjacent
    instances within one coarse support must still be treated as ambiguous.
    The support mask is retained separately; it never erases image evidence.
    """
    image, depth, k = np.asarray(image), np.asarray(depth), np.asarray(k, float).reshape(3, 3)
    if (image.shape[:2] != depth.shape or not np.isfinite(k).all()
            or k[0, 0] <= 0 or k[1, 1] <= 0):
        raise ValueError('Registered RGB/depth calibration mismatch')
    rows, cols = np.nonzero(np.isfinite(depth) & (depth > 0))
    rays = np.linalg.solve(k, np.stack((cols, rows, np.ones_like(cols))))
    world = (np.asarray(rotation) @ (rays * depth[rows, cols])).T + np.asarray(translation)
    half = float(spec['resolution']) / 2
    # Bound peak allocation by processing each support square independently.
    mask = np.zeros(len(rows), dtype=bool)
    for xy in spec['support_xy']:
        mask |= np.all(np.abs(world[:, :2] - xy) <= half, axis=1)
    if np.count_nonzero(mask) < min_pixels:
        raise ValueError('Insufficient depth-supported candidate pixels')
    rr, cc = rows[mask], cols[mask]
    x0, x1, y0, y1 = int(cc.min()), int(cc.max())+1, int(rr.min()), int(rr.max())+1
    if min(x1-x0, y1-y0) < 4:
        raise ValueError('Candidate crop is too small')
    selected = np.zeros(depth.shape, dtype=bool); selected[rr, cc] = True
    cropped, bbox, crop_mask, quality = candidate_rgb_crop(image, selected)
    if scene_context:
        # A coarse map patch may cover only planks/panels of a larger object.
        # Preserve the original RGB context and its measured seed separately.
        # This is not a segmented object mask or an identity assertion.
        cropped,bbox,crop_mask=image.copy(),[0,0,image.shape[1],image.shape[0]],selected.copy()
        quality.update(uses_scene_context=True,
            candidate_bbox=[x0/image.shape[1],y0/image.shape[0],x1/image.shape[1],y1/image.shape[0]])
    metadata = dict(candidate_id=spec['object_id'], bbox_xyxy=bbox, crop_quality=quality,
                    candidate_kind=spec.get('candidate_kind', 'object'),
                    supported_pixels=len(rr), image_size=[image.shape[1],image.shape[0]],
                    depth_support_fraction=float(selected[y0:y1, x0:x1].mean()),
                    depth_median_m=float(np.median(depth[rr, cc])),
                    depth_p10_p90_m=np.percentile(depth[rr, cc], [10, 90]).tolist(),
                    depth_association='map_support_not_instance_identity')
    result = (cropped, metadata)
    return (*result, crop_mask) if return_mask else result


def depth_components(allowed, depth, k, crop_origin=(0, 0)):
    """Label depth-continuous surfaces among ``allowed`` pixels.

    Two 4-neighbours join when their back-projected points are within a 5 cm
    noise allowance plus two projected pixel pitches, capped at 15 cm. This is
    observation association, never navigation clearance. Depth holes are never
    filled. Returns the allowed pixel rows, columns and one label per pixel.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    allowed = np.asarray(allowed, dtype=bool)
    depth = np.asarray(depth, dtype=float)
    h, w = allowed.shape
    rr, cc = np.nonzero(allowed)
    index = np.full(allowed.shape, -1, dtype=np.int32)
    index[rr, cc] = np.arange(len(rr))
    z = depth[rr, cc]
    points = np.column_stack(((cc+crop_origin[0]-k[0,2])*z/k[0,0],
                              (rr+crop_origin[1]-k[1,2])*z/k[1,1], z))
    sources, targets = [], []
    for dy, dx in ((0, 1), (1, 0)):
        valid = (rr+dy < h) & (cc+dx < w)
        a = np.flatnonzero(valid)
        b = index[rr[valid]+dy, cc[valid]+dx]
        valid = b >= 0; a, b = a[valid], b[valid]
        allowance = np.minimum(.15, .05+2*np.minimum(z[a], z[b])/min(k[0,0], k[1,1]))
        continuous = np.linalg.norm(points[a]-points[b], axis=1) <= allowance
        sources.append(a[continuous]); targets.append(b[continuous])
    a, b = np.concatenate(sources), np.concatenate(targets)
    adjacency = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(len(rr), len(rr))).tocsr()
    _, labels = connected_components(adjacency, directed=False)
    return rr, cc, labels


def candidate_surface_support(answer, seed_mask, depth, k, crop_origin=(0, 0), *, allow_sparse_seed=False,
                              allow_contradicted_identity=False):
    """Measured depth continuity inside an already associated visual object.

    Map cells seed the surface, not its exact silhouette. Never fill depth holes,
    cross a depth discontinuity, or grow beyond the localized object box. This
    supplies pixel association only; it establishes neither identity nor OCR.
    Segmented instances retain their original instance masks instead.
    """
    from .text_evidence import localized_candidate
    import math
    seed = np.asarray(seed_mask, dtype=bool)
    empty = np.zeros_like(seed)
    diagnostic = dict(basis='registered_depth_surface', supported=False)
    identity = answer.get('target_identity') or {}
    # Context association can also ground an adequately seen wrong-type
    # candidate. This supports negative feedback, never positive completion or
    # text evidence for an unverified identity.
    visible_contradiction = (allow_contradicted_identity
        and isinstance(identity, dict) and identity.get('status') == 'contradicted'
        and bool(str(identity.get('evidence', '')).strip())
        and answer.get('verdict') == 'not_satisfied'
        and bool(str(answer.get('contradicted_requirement', '')).strip()))
    if (answer.get('candidate_match') is not True or answer.get('view_adequacy') != 'adequate'
            or not isinstance(identity, dict)
            or not (identity.get('status') == 'supported' or visible_contradiction)
            or not localized_candidate(answer, seed,
                minimum_support_fraction=0. if allow_sparse_seed else .15)['supported']):
        return empty, dict(diagnostic, reason='candidate_not_associated')
    if visible_contradiction:
        diagnostic['identity_basis'] = 'visible_contradiction'
    depth = np.asarray(depth, dtype=float)
    k = np.asarray(k, dtype=float).reshape(3, 3)
    if depth.shape != seed.shape or not np.isfinite(k).all() or min(k[0,0], k[1,1]) <= 0:
        return empty, dict(diagnostic, reason='depth_calibration_mismatch')
    h, w = seed.shape
    x0, y0, x1, y1 = answer['target_bbox']
    allowed = np.zeros_like(seed)
    allowed[math.floor(y0*h):math.ceil(y1*h), math.floor(x0*w):math.ceil(x1*w)] = True
    allowed &= np.isfinite(depth) & (depth > 0)
    rr, cc = np.nonzero(allowed)
    if len(rr) < 24:
        return empty, dict(diagnostic, reason='surface_depth_missing')
    rr, cc, labels = depth_components(allowed, depth, k, crop_origin)
    counts = np.bincount(labels[seed[rr, cc]], minlength=int(labels.max())+1)
    winner = int(counts.argmax())
    share = float(counts[winner]/max(1, counts.sum()))
    if counts[winner] < 24 or share <= .5:
        return empty, dict(diagnostic, reason='surface_seed_ambiguous', dominant_seed_fraction=share)
    result = np.zeros_like(seed); result[rr[labels == winner], cc[labels == winner]] = True
    return result, dict(diagnostic, supported=True, reason='seeded_depth_component',
        dominant_seed_fraction=share, seed_pixels=int(counts[winner]), surface_pixels=int(result.sum()),
        object_bbox=answer['target_bbox'], noise_allowance_m=.05, max_neighbor_step_m=.15)
