"""Measured RGB-D vehicle instances; ambiguous associations never fuse tracks."""
from dataclasses import dataclass
from pathlib import Path
import math
import uuid
import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class InstanceConfig:
    voxel_m: float = .15
    match_distance_m: float = .35
    minimum_overlap: float = .35
    appearance_similarity: float = .85
    visual_match_distance_m: float = 3.
    minimum_points: int = 40
    minimum_observations: int = 2
    ttl_s: float = 120.
    capacity: int = 128


def project_depth(depth, k, rotation, translation):
    k = np.asarray(k, float).reshape(3, 3)
    rotation, translation = np.asarray(rotation, float), np.asarray(translation, float)
    if (rotation.shape != (3, 3) or translation.shape != (3,) or
            not all(np.isfinite(a).all() for a in (k, rotation, translation)) or
            k[0,0] <= 0 or k[1,1] <= 0):
        raise ValueError('Invalid registered-depth calibration/TF')
    rows, cols = np.indices(depth.shape)
    rays = np.linalg.solve(k, np.stack((cols.ravel(), rows.ravel(), np.ones(depth.size))))
    z = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    with np.errstate(invalid='ignore'):
        return ((rotation @ (rays * z.ravel())).T + translation).reshape(*depth.shape, 3)


def appearance(rgb, mask):
    import cv2
    hsv = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2HSV)
    # Include achromatic brightness; color alone is never an identity test.
    hist = cv2.calcHist([hsv], [0,1,2], mask.astype('uint8'), [12,4,4], [0,180,0,256,0,256]).ravel()
    return hist / max(np.linalg.norm(hist), 1e-12)


def local_features(rgb, mask):
    import cv2
    rows,cols=np.nonzero(mask)
    if not len(rows):return dict(keypoints=[],descriptors=[])
    x0,x1,y0,y1=cols.min(),cols.max()+1,rows.min(),rows.max()+1
    image=rgb[y0:y1,x0:x1];selected=mask[y0:y1,x0:x1].astype('uint8')*255
    scale=320/max(image.shape[:2])
    image=cv2.resize(image,None,fx=scale,fy=scale)
    selected=cv2.resize(selected,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)
    detector=cv2.ORB_create(nfeatures=192,edgeThreshold=7,patchSize=15,fastThreshold=7)
    keys,descriptors=detector.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),selected)
    if descriptors is None:return dict(keypoints=[],descriptors=[])
    return dict(keypoints=[[k.pt[0]/image.shape[1],k.pt[1]/image.shape[0]] for k in keys],
                descriptors=descriptors.tolist())


def visual_correspondence(a,b):
    """Distinctive local feature agreement with a distributed homography consensus."""
    import cv2
    da,db=np.asarray(a.get('descriptors',[]),np.uint8),np.asarray(b.get('descriptors',[]),np.uint8)
    if len(da)<12 or len(db)<12:return False
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    forward=matcher.knnMatch(da,db,k=2);backward=matcher.knnMatch(db,da,k=2)
    reverse={(m.queryIdx,m.trainIdx) for pair in backward if len(pair)==2 for m,n in [pair] if m.distance<.7*n.distance}
    matches=[m for pair in forward if len(pair)==2 for m,n in [pair]
             if m.distance<.7*n.distance and (m.trainIdx,m.queryIdx) in reverse]
    if len(matches)<12:return False
    pa=np.asarray(a['keypoints'],np.float32)[[m.queryIdx for m in matches]]
    pb=np.asarray(b['keypoints'],np.float32)[[m.trainIdx for m in matches]]
    transform,inliers=cv2.findHomography(pa,pb,cv2.RANSAC,.025)
    if transform is None or inliers is None:return False
    keep=inliers.ravel().astype(bool)
    if keep.sum()<12 or keep.mean()<.7:return False
    # Avoid accepting one tiny emblem or repeated grille strip as the entire car.
    return bool(np.all(np.ptp(pa[keep],axis=0)>[.25,.15]) and
                np.all(np.ptp(pb[keep],axis=0)>[.25,.15]))


def observations(rgb, depth, k, rotation, translation, detections, config=InstanceConfig()):
    import cv2
    if rgb.shape[:2] != depth.shape:
        raise ValueError('RGB and registered depth dimensions differ')
    world = project_depth(depth, k, rotation, translation)
    output = []
    for det in detections:
        mask = np.asarray(det['mask'], bool)
        if mask.shape != depth.shape:
            raise ValueError('Segmentation mask is not in RGB coordinates')
        # Discard uncertain mask borders and overlapping instance pixels.
        interior = cv2.erode(mask.astype('uint8'), np.ones((3,3), 'uint8')).astype(bool)
        for other in detections:
            if other is not det:
                interior &= ~np.asarray(other['mask'], bool)
        valid = interior & np.isfinite(depth) & (depth > .2) & (depth < 40.)
        pts = world[valid]
        if len(pts) < config.minimum_points:
            continue
        # Robust depth limits remove isolated stereo mismatches, without flattening terrain.
        z = depth[valid]; lo, hi = np.quantile(z, [.05,.95])
        pts = pts[(z >= lo) & (z <= hi)]
        voxels, indices = np.unique(np.floor(pts/config.voxel_m).astype(int), axis=0, return_index=True)
        pts = pts[indices]
        if len(pts) < 12:
            continue
        if len(pts) > 1024:
            pts = pts[np.linspace(0,len(pts)-1,1024,dtype=int)]
        output.append(dict(label=det['label'], confidence=float(det['confidence']),
            points=pts.tolist(), appearance=appearance(rgb, interior).tolist(),
            **local_features(rgb, mask),
            bbox=list(map(float, det['bbox'])), mask=mask))
    return output


def association_score(a, b, config=InstanceConfig()):
    """Appearance plus shared surfaces or distinctive visual correspondence."""
    if a['label'] != b['label']:
        return None
    pa, pb = np.asarray(a['points']), np.asarray(b['points'])
    fa, fb = np.asarray(a['appearance']), np.asarray(b['appearance'])
    similarity = float(np.dot(fa,fb)/max(np.linalg.norm(fa)*np.linalg.norm(fb),1e-12))
    if similarity < config.appearance_similarity:
        return None
    ab = cKDTree(pb).query(pa)[0] <= config.match_distance_m
    ba = cKDTree(pa).query(pb)[0] <= config.match_distance_m
    overlap = min(np.mean(ab), np.mean(ba))
    if overlap >= config.minimum_overlap:return float(overlap*similarity)
    # A partial view need not cover most of the previously seen surface.
    # Require substantial measured containment and appearance agreement; nearby
    # centers or similar colors alone still cannot establish an identity.
    if ((np.mean(ab) >= .8 and np.count_nonzero(ab) >= 24) or
            (np.mean(ba) >= .8 and np.count_nonzero(ba) >= 24)):
        return float(max(np.mean(ab), np.mean(ba))*similarity)
    separation=np.linalg.norm(np.median(pa,axis=0)-np.median(pb,axis=0))
    if separation<=config.visual_match_distance_m and visual_correspondence(a,b):
        return float(.5*similarity)
    return None


def body_axis(points):
    """An unoriented long-body axis, only when enough elongated surface is observed."""
    points = np.asarray(points, float)
    if np.ptp(points[:,2]) < .4:
        return None  # Ground-like stereo returns cannot establish a car body axis.
    p = points[:,:2]
    center = np.median(p, axis=0)
    values, vectors = np.linalg.eigh(np.cov((p-center).T))
    axis = vectors[:,-1]
    length = np.ptp((p-center) @ axis)
    # A front bumper by itself does not establish the long axis of a car.
    if values[-1] / max(values[0],1e-6) < 3. or length < 2.8:
        return None
    return dict(center=center.tolist(), axis=axis.tolist(), observed_length_m=float(length),
                basis='elongated_measured_surface', orientation='unoriented')


class InstanceTracker:
    def __init__(self, config=InstanceConfig()):
        self.config=config
        self.reset()

    def reset(self):
        self.session=uuid.uuid4().hex; self.tracks={}; self.next_id=0; self.last_stamp=-1

    def update(self, observations, stamp_ns):
        if stamp_ns <= self.last_stamp:
            return []  # Repeated/out-of-order frames cannot build confirmation.
        self.last_stamp=stamp_ns
        self.tracks={k:v for k,v in self.tracks.items()
                     if 0 <= stamp_ns-v['stamp_ns'] <= self.config.ttl_s*1e9}
        matches={}
        for i, obs in enumerate(observations):
            candidates=[k for k,t in self.tracks.items() if association_score(obs,t,self.config) is not None]
            if len(candidates)==1:
                matches[i]=candidates[0]
        # One-to-one only: two masks claiming a track invalidate BOTH claims.
        accepted={i:k for i,k in matches.items() if list(matches.values()).count(k)==1}
        current=[]
        for i, obs in enumerate(observations):
            identity=accepted.get(i)
            if identity is None:
                identity=f'{self.session}:{self.next_id}';self.next_id+=1
                count=1
            else:
                count=self.tracks[identity]['observations']+1
            record={k:v for k,v in obs.items() if k!='mask'}
            # Keep current measured surface, not an ever-growing box joining neighbors.
            record.update(id=identity,stamp_ns=int(stamp_ns),observations=count,
                          confirmed=count>=self.config.minimum_observations,
                          body_axis=body_axis(record['points']))
            # Ambiguous masks must not seed more competing persistent tracks.
            # They remain unconfirmed observations until association is unique.
            ambiguous = i not in accepted and any(
                association_score(obs, t, self.config) is not None for t in self.tracks.values())
            if not ambiguous:
                self.tracks[identity]=record
            current.append(record)
        if len(self.tracks)>self.config.capacity:
            keep=sorted(self.tracks,key=lambda k:self.tracks[k]['stamp_ns'],reverse=True)[:self.config.capacity]
            self.tracks={k:self.tracks[k] for k in keep}
        return current


class VehicleSegmenter:
    """Explicit local checkpoint; never downloads a model during a mission."""
    def __init__(self, weights, device='cpu', confidence=.5):
        if not weights or not Path(weights).is_file():
            raise ValueError('Configure an existing instance_weights segmentation checkpoint')
        from ultralytics import YOLO
        self.model=YOLO(weights, task='segment');self.device=device;self.confidence=confidence
        if self.model.task != 'segment':
            raise ValueError('Vehicle instance model must produce segmentation masks')

    def __call__(self, rgb):
        from PIL import Image
        result=self.model.predict(Image.fromarray(rgb),device=self.device,conf=self.confidence,
                                  retina_masks=True,verbose=False)[0]
        if result.masks is None:
            return []
        detections=[]
        for box, mask in zip(result.boxes, result.masks.data.cpu().numpy()):
            label=result.names[int(box.cls.item())]
            if label not in ('car','truck','bus'):
                continue
            detections.append(dict(label=label,confidence=float(box.conf.item()),
                bbox=box.xyxy[0].cpu().tolist(),mask=mask>.5))
        return detections


class CandidateMatchError(ValueError):
    def __init__(self, reason, scores):
        self.reason = reason
        self.diagnostics = dict(reason=reason, instance_count=len(scores), scores=scores)
        super().__init__(reason + ': ' + str(self.diagnostics))


def select_instance(spec, observations):
    """Select a unique measured instance for candidate support; never nearest box."""
    support=np.asarray(spec['support_xy'],float); half=float(spec['resolution'])/2
    scores=[]
    for obs in observations:
        pts=np.asarray(obs['points'])[:,:2]
        counts=[]; inside=np.zeros(len(pts),dtype=bool)
        for c in support:
            hit=np.all(np.abs(pts-c)<=half,axis=1)
            counts.append(np.count_nonzero(hit)); inside |= hit
        per_cell=np.asarray(counts)
        # Count unique points: points on shared cell boundaries count once.
        scores.append(dict(points=int(inside.sum()), cell_fraction=float(np.mean(per_cell>=3)),
                           instance_fraction=float(np.mean(inside))))
    usable=[i for i,s in enumerate(scores) if s['points']>=12 and
            (s['cell_fraction']>=.5 or s['instance_fraction']>=.8)]
    if not usable:
        raise CandidateMatchError('no_supported_vehicle', scores)
    if len(usable)!=1:
        raise CandidateMatchError('multiple_supported_vehicles', scores)
    i=usable[0]
    if sum(s['points'] for j,s in enumerate(scores) if j!=i) > .2*scores[i]['points']:
        raise CandidateMatchError('candidate_overlaps_adjacent_vehicles', scores)
    obs=observations[i]
    expected=spec.get('visual_instance')
    if expected and association_score(obs,expected) is None:
        raise CandidateMatchError('graph_instance_conflict', scores)
    return obs


def instance_crop(rgb, obs, return_quality=False):
    from .candidate_grounding import candidate_rgb_crop
    image, bbox, _, quality = candidate_rgb_crop(rgb, obs['mask'])
    return (image, bbox, quality) if return_quality else (image, bbox)


def plate_surface(answer, bbox, mask, depth, k, rotation, translation):
    """Validate image ROI and fit its measured plane; no guessed car/plate height."""
    box=np.asarray(answer.get('plate_bbox',[]),float)
    if (answer.get('plate_visible') is not True or box.shape!=(4,) or not np.isfinite(box).all()
            or np.any(box<0) or np.any(box>1) or np.any(box[2:]<=box[:2])):
        raise ValueError('No localized visible plate')
    x0,y0,x1,y1=bbox
    lo=np.floor([x0,y0]+box[:2]*[x1-x0,y1-y0]).astype(int)
    hi=np.ceil([x0,y0]+box[2:]*[x1-x0,y1-y0]).astype(int)
    width,height=hi-lo
    if min(width,height)<4 or not 1.2 <= width/height <= 7.:
        raise ValueError('Plate ROI is too small or has unsupported geometry')
    roi=mask[lo[1]:hi[1],lo[0]:hi[0]]
    if roi.size==0 or np.mean(roi)<.9:
        raise ValueError('Plate ROI lies outside the selected vehicle')
    region=np.zeros(depth.shape,bool);region[lo[1]:hi[1],lo[0]:hi[0]]=roi
    valid=region & np.isfinite(depth) & (depth>.2)
    if valid.sum()<24 or valid.sum()/region.sum()<.7:
        raise ValueError('Plate depth is insufficient')
    pts=project_depth(depth,k,rotation,translation)[valid]
    center=np.median(pts,axis=0)
    # Trim stereo outliers before plane fitting; reject mixed-depth regions.
    distance=np.linalg.norm(pts-center,axis=1)
    pts=pts[distance<=np.quantile(distance,.9)]
    _,s,v=np.linalg.svd(pts-center,full_matrices=False)
    normal=v[-1]
    if s[1]<1e-4 or s[-1]/s[1]>.2 or np.quantile(np.abs((pts-center)@normal),.9)>.04:
        raise ValueError('Plate surface is not a coherent measured plane')
    if np.dot(normal,np.asarray(translation)-center)<0:normal=-normal
    horizontal=np.linalg.norm(normal[:2])
    if horizontal<.8:
        raise ValueError('Plate surface is not sufficiently vertical')
    # Require a near-frontal view for reading, but retain an oblique surface to plan a better view.
    camera=np.asarray(translation)-center;camera/=np.linalg.norm(camera)
    incidence=float(np.dot(camera,normal))
    return dict(point=center.tolist(),normal=normal.tolist(),pixel_height=int(height),
                capture_range_m=float(np.linalg.norm(np.asarray(translation)-center)),
                incidence_cosine=incidence,readable_geometry=bool(height>=16 and incidence>=.85),
                basis='vlm_roi_validated_by_instance_mask_and_depth',bbox_xyxy=[*lo.tolist(),*hi.tolist()])
