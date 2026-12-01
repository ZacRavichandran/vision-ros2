"""Associate a requested object part with its measured parent and capture location.

This checks geometry only. Semantic approval still requires the model verdict.
Whole-object segmented verification retains its existing path.
"""
import math
import numpy as np
from vision_ros2.candidate_grounding import candidate_surface_support, depth_components
from vision_ros2.text_evidence import localized_candidate


CROPPED_PART_MIN_PIXELS = 400

# Amendment 54 (user 2026-12-01: "sometimes it can be seen from the image but the map
# outline doesn't match up"). See _model_box_component.
MODEL_BOX_MIN_SEED_SHARE = .2
MODEL_BOX_MIN_PIXELS = 300
MODEL_BOX_MIN_BOX_FRACTION = .05


def _model_box_component(answer, seed, depth, k, origin, measured, candidate_kind):
    """Visible-part contract only: ground a verified object on its own measured surface.

    The mapped candidate (seed) can mix the object with a neighbour (flooded-jackal-v2-21:
    one outline covered a boat and the tree beside it), and a hull seen at range breaks
    into several depth pieces. The seed's surface then neither dominates the model's box
    nor stays unambiguous, and the existing checks reject a correctly identified object.

    Accept instead when ALL hold: an object (not free-surface) candidate; the model
    reports one identifiable whole object with supported identity (checked by the
    caller); >=90% of the seed lies inside the model's box; among the depth-continuous
    surfaces in that box, one holds >=20% (and >=24 px) of the in-box seed, and the
    largest such surface has >=300 px and fills >=5% of the box. That surface is the
    measured visible part; its median point is the reported location.

    Offline check on 376 stored captures (68 runs): 26 newly grounded object views,
    all on a scene boat or ship; the one free-surface case is excluded by kind.
    """
    if (candidate_kind != 'object' or answer.get('localization_kind') != 'whole_object'
            or measured.get('reason') != 'candidate_localization_mismatch'):
        return measured, None
    seed = np.asarray(seed, dtype=bool); depth = np.asarray(depth, dtype=float)
    if localized_candidate(answer, seed, 0.).get('support_coverage', 0.) < .9:
        return measured, None
    h, w = seed.shape; x0, y0, x1, y1 = answer['target_bbox']
    box = np.zeros_like(seed)
    box[math.floor(y0*h):math.ceil(y1*h), math.floor(x0*w):math.ceil(x1*w)] = True
    allowed = box & np.isfinite(depth) & (depth > 0)
    if allowed.sum() < 24:
        return measured, None
    rr, cc, labels = depth_components(allowed, depth, k, origin)
    in_seed = seed[rr, cc]; seed_pixels = int(in_seed.sum())
    if seed_pixels < 24:
        return measured, None
    seed_counts = np.bincount(labels[in_seed], minlength=int(labels.max())+1)
    sizes = np.bincount(labels, minlength=int(labels.max())+1)
    eligible = np.flatnonzero((seed_counts >= 24) & (seed_counts >= MODEL_BOX_MIN_SEED_SHARE*seed_pixels))
    if not len(eligible):
        return measured, None
    winner = int(eligible[np.argmax(sizes[eligible])])
    pixels = int(sizes[winner])
    if pixels < MODEL_BOX_MIN_PIXELS or pixels < MODEL_BOX_MIN_BOX_FRACTION*box.sum():
        return measured, None
    component = np.zeros_like(seed); component[rr[labels == winner], cc[labels == winner]] = True
    # Same guard as the cropped-part exception: a foreground patch cannot borrow the
    # identity of a farther boxed object (its depth lies outside the box's bulk).
    p25, p75 = np.percentile(depth[allowed], [25, 75])
    median = float(np.median(depth[component]))
    if not p25-1. <= median <= p75+1.:
        return measured, None
    return dict(measured, supported=True, reason='supported', fill_exception='model_box_component',
                model_box_component=dict(surface_pixels=pixels, box_fraction=float(pixels/box.sum()),
                    seed_pixels_in_box=seed_pixels, seed_pixels_on_surface=int(seed_counts[winner]),
                    surfaces_holding_seed=int((seed_counts > 0).sum()), surface_median_depth_m=median,
                    box_depth_p25_p75_m=[float(p25), float(p75)])), component


def _cropped_visible_part(answer, seed, depth, k, origin, measured):
    """Visible-part contract only: a confirmed object too large/close to fit the view.

    flooded-original-spawn-19: three close views of the boat had VLM-supported identity,
    but the hull filled and overflowed the frame, so the measured surface grown from the
    mapped seed covered only 3-16% of the model's box and failed the 50% dominance test.
    Accept the mapped candidate as a measured visible part of that verified object only
    when: the answer is a cropped whole object (partial visibility); >=90% of the seed lies
    inside the box; the seed's registered-depth surface is supported, >=400 px and mostly
    inside the box; the box is >=80% measured solid depth (excludes hollow outlines); and
    the surface's median depth is within [p25-1 m, p75+1 m] of the box depth (excludes a
    foreground patch credited with a farther object). Location stays the measured surface.
    """
    from .text_evidence import localized_candidate
    if not (answer.get('localization_kind') == 'whole_object' and answer.get('feature_visibility') == 'partial'
            and measured.get('reason') == 'candidate_localization_mismatch'):
        return measured
    if localized_candidate(answer, seed, 0.).get('support_coverage', 0.) < .9:
        return measured
    surface, diagnostic = candidate_surface_support(answer, seed, depth, k, origin, allow_sparse_seed=True)
    if diagnostic.get('supported') is not True:
        return measured
    h, w = seed.shape; x0, y0, x1, y1 = answer['target_bbox']
    box = np.zeros_like(seed, dtype=bool)
    box[math.floor(y0*h):math.ceil(y1*h), math.floor(x0*w):math.ceil(x1*w)] = True
    valid = np.isfinite(depth) & (depth > 0)
    selected = surface & box & valid
    if (selected.sum() < CROPPED_PART_MIN_PIXELS or selected.sum() < .5*max(1, (surface & valid).sum())
            or (box & valid).sum() < .8*box.sum()):
        return measured
    p25, p75 = np.percentile(depth[box & valid], [25, 75])
    median = float(np.median(depth[selected]))
    if not p25-1. <= median <= p75+1.:
        return measured
    return dict(measured, supported=True, reason='supported', fill_exception='cropped_visible_part',
                cropped_part=dict(surface_pixels=int(selected.sum()), box_valid_fraction=float((box & valid).sum()/box.sum()),
                                  surface_median_depth_m=median, box_depth_p25_p75_m=[float(p25), float(p75)]))


def localize_visible_part(answer, seed, depth, k, world_rotation, world_translation, *,
                          crop_origin=(0,0), world_frame='', image_stamp_ns=0, depth_stamp_ns=0,
                          candidate_kind=None):
    """Ground the actually visible identity-bearing part, never hidden extent.

    Called only for the explicit visible-part contract. Keep the ordinary
    seed anchor and unique registered-depth surface/50% support thresholds.
    Image-edge clipping is allowed because the localized subject is visible
    evidence, not an assertion that the entire physical object was inspected.
    """
    from .visual_obligations import verified_visible_part
    from .text_evidence import contextual_localization
    fail=lambda reason:dict(supported=False,reason=reason)
    if not verified_visible_part(answer):
        return fail('visible_part_identity_unverified')
    if not isinstance(answer.get('observed_entity'),str) or not answer['observed_entity'].strip():
        return fail('visible_part_entity_missing')
    if answer.get('localization_kind') == 'object_part':
        return localize_requested_feature(answer, seed, depth, k, world_rotation, world_translation,
            crop_origin=crop_origin, world_frame=world_frame, image_stamp_ns=image_stamp_ns,
            depth_stamp_ns=depth_stamp_ns, visible_part=True)
    try:
        seed=np.asarray(seed,bool);depth=np.asarray(depth,float);k=np.asarray(k,float).reshape(3,3)
        R=np.asarray(world_rotation,float).reshape(3,3);t=np.asarray(world_translation,float).reshape(3)
        if (seed.ndim!=2 or seed.shape!=depth.shape or not np.isfinite(k).all()
                or min(k[0,0],k[1,1])<=0 or not np.isfinite(R).all() or not np.isfinite(t).all()
                or np.shape(crop_origin)!=(2,) or not np.isfinite(crop_origin).all()
                or not np.allclose(R.T@R,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1.,atol=1e-5)
                or not isinstance(world_frame,str) or not world_frame
                or any(isinstance(s,bool) or not isinstance(s,(int,np.integer)) or s<=0 for s in [image_stamp_ns,depth_stamp_ns])
                or abs(image_stamp_ns-depth_stamp_ns)>50_000_000):
            return fail('invalid_visible_part_capture_geometry')
        localized=contextual_localization(answer,seed,depth,k,crop_origin)
        if not localized.get('supported'):
            localized=_cropped_visible_part(answer,seed,depth,k,crop_origin,localized)
        model_box=None
        if not localized.get('supported'):
            localized,model_box=_model_box_component(answer,seed,depth,k,crop_origin,localized,candidate_kind)
        if not localized.get('supported'):
            return localized
        if model_box is not None:
            # Amendment 54: the model-box surface is already inside the box with valid depth.
            selected=model_box
        else:
            surface,diagnostic=candidate_surface_support(answer,seed,depth,k,crop_origin,allow_sparse_seed=True)
            if diagnostic.get('supported') is not True:
                return fail('visible_part_surface_unresolved')
            h,w=seed.shape;x0,y0,x1,y1=answer['target_bbox'];box=np.zeros_like(seed)
            box[math.floor(y0*h):math.ceil(y1*h),math.floor(x0*w):math.ceil(x1*w)]=True
            selected=surface&box&np.isfinite(depth)&(depth>0)
            whole_object_exception = (localized.get('fill_exception') == 'spanning_surface_whole_object'
                and answer.get('feature_visibility') == 'fully_visible'
                and answer.get('localization_kind') == 'whole_object')
            cropped_exception = (localized.get('fill_exception') == 'cropped_visible_part'
                and selected.sum() >= CROPPED_PART_MIN_PIXELS)
            if selected.sum()<24 or (selected.sum()/max(1,box.sum())<.5
                                     and not (whole_object_exception or cropped_exception)):
                return fail('visible_part_surface_not_dominant')
        yy,xx=np.nonzero(selected);z=depth[yy,xx]
        pts=np.column_stack(((xx+crop_origin[0]-k[0,2])*z/k[0,0],
            (yy+crop_origin[1]-k[1,2])*z/k[1,1],z));xyz=np.median(pts@R.T+t,axis=0).tolist()
        return dict(localized,basis='visible_part_registered_depth',reason='measured_visible_part',
            feature_location=dict(x_m=xyz[0],y_m=xyz[1],z_m=xyz[2],frame_id=world_frame,
                image_stamp_ns=int(image_stamp_ns),depth_stamp_ns=int(depth_stamp_ns),
                supported_pixels=int(selected.sum()),basis='registered_depth_visible_part_component'))
    except (ValueError,TypeError,KeyError,IndexError):
        return fail('invalid_visible_part_capture_geometry')


def scene_entity_visible(answer, shape, visible_part=False):
    """Positive scene evidence must localize the requested entity inside the view."""
    if (answer.get('feature_visibility') not in (('fully_visible','partial') if visible_part else ('fully_visible',))
            or answer.get('localization_kind') not in ('whole_object', 'object_part')
            or not isinstance(answer.get('observed_entity'), str)
            or not answer['observed_entity'].strip()):
        return dict(supported=False, reason='requested_entity_visibility_unresolved')
    check = localized_candidate(answer, np.ones(shape, dtype=bool), 0.)
    if check['reason'] in ('candidate_localization_invalid', 'candidate_localization_missing'):
        return dict(supported=False, reason='requested_entity_localization_invalid')
    h, w = shape
    x0, y0, x1, y1 = answer['target_bbox']
    if not visible_part and (math.floor(x0*w) <= 0 or math.floor(y0*h) <= 0
            or math.ceil(x1*w) >= w or math.ceil(y1*h) >= h):
        return dict(supported=False, reason='requested_entity_clipped')
    return dict(supported=True, reason='requested_entity_inside_view')

def _components(depth,k,allowed,origin):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rr,cc=np.nonzero(allowed & np.isfinite(depth) & (depth>0));z=depth[rr,cc]
    if not len(rr):return rr,cc,np.empty(0,int)
    index=np.full(depth.shape,-1,int);index[rr,cc]=np.arange(len(rr))
    pts=np.column_stack(((cc+origin[0]-k[0,2])*z/k[0,0],(rr+origin[1]-k[1,2])*z/k[1,1],z))
    sources=[];targets=[]
    for dy,dx in [(0,1),(1,0)]:
        valid=(rr+dy<depth.shape[0])&(cc+dx<depth.shape[1]);a=np.flatnonzero(valid);b=index[rr[valid]+dy,cc[valid]+dx];ok=b>=0;a,b=a[ok],b[ok]
        allowance=np.minimum(.15,.05+2*np.minimum(z[a],z[b])/min(k[0,0],k[1,1]));ok=np.linalg.norm(pts[a]-pts[b],axis=1)<=allowance;sources.extend(a[ok]);targets.extend(b[ok])
    graph=coo_matrix((np.ones(len(sources),bool),(sources,targets)),shape=(len(rr),len(rr))).tocsr();_,labels=connected_components(graph,directed=False)
    return rr,cc,labels

def localize_requested_feature(answer,seed,depth,k,world_rotation,world_translation,*,crop_origin=(0,0),world_frame='',image_stamp_ns=0,depth_stamp_ns=0,visible_part=False):
    fail=lambda reason,**details:dict(supported=False,reason=reason,**details)
    if answer.get('localization_kind')!='object_part':return fail('not_part_path')
    if (answer.get('verdict')!='satisfied' or answer.get('candidate_match') is not True or answer.get('view_adequacy')!='adequate'
        or not isinstance(answer.get('target_identity'), dict)
        or answer['target_identity'].get('status')!='supported'
        or not isinstance(answer.get('parent_identity'), dict)
        or answer['parent_identity'].get('status')!='supported'
        or any(not isinstance(answer[key].get('evidence'), str) or not answer[key]['evidence'].strip()
               for key in ('target_identity', 'parent_identity'))
        or answer.get('feature_visibility') not in (('fully_visible','partial') if visible_part else ('fully_visible',))):return fail('semantic_or_visibility_evidence_unresolved')
    try:
        seed=np.asarray(seed,bool);depth=np.asarray(depth,float);k=np.asarray(k,float).reshape(3,3);R=np.asarray(world_rotation,float).reshape(3,3);t=np.asarray(world_translation,float).reshape(3)
        if seed.ndim!=2 or seed.shape!=depth.shape or not np.isfinite(k).all() or min(k[0,0],k[1,1])<=0 or not np.isfinite(R).all() or not np.isfinite(t).all() or np.shape(crop_origin)!=(2,) or not np.isfinite(crop_origin).all():return fail('invalid_geometry')
        if not np.allclose(R.T@R,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(R),1.,atol=1e-5):return fail('invalid_rotation')
        if not isinstance(world_frame,str) or not world_frame or any(isinstance(s,bool) or not isinstance(s,(int,np.integer)) or s<=0 for s in [image_stamp_ns,depth_stamp_ns]) or abs(image_stamp_ns-depth_stamp_ns)>50_000_000:return fail('missing_capture_provenance')
    except (ValueError,TypeError):return fail('invalid_geometry')
    visible=scene_entity_visible(answer,seed.shape,visible_part=visible_part)
    if not visible['supported']:return visible
    parent=answer.get('parent_bbox');feature=answer.get('target_bbox');pa=dict(answer,target_bbox=parent,target_identity=answer['parent_identity'])
    # A small map patch need not fill15% of its entire physical parent.
    # Anchor at least24 pixels and half the ORIGINAL seed inside the parent;
    # the connected measured surface below must still fill at least50% of it.
    # Whole-object localization keeps its separate density requirement.
    anchor=localized_candidate(pa,seed,minimum_support_fraction=0.)
    if not anchor['supported']:return fail('parent_not_anchored',parent=anchor)
    fc=localized_candidate(answer,seed,0.)
    if fc['reason'] in ['candidate_localization_invalid','candidate_localization_missing']:return fail('invalid_feature')
    if not visible_part and not (0<feature[0]<feature[2]<1 and 0<feature[1]<feature[3]<1):return fail('feature_touches_image_boundary')
    if not (parent[0]<=feature[0]<feature[2]<=parent[2] and parent[1]<=feature[1]<feature[3]<=parent[3]):return fail('feature_outside_parent')
    ps,pdiag=candidate_surface_support(pa,seed,depth,k,crop_origin,allow_sparse_seed=True);pc=localized_candidate(pa,ps,.5)
    if not pc['supported']:return fail('parent_surface_not_dominant',surface=pdiag,parent=pc)
    h,w=seed.shape;x0,y0,x1,y1=feature;box=np.zeros_like(seed);box[math.floor(y0*h):math.ceil(y1*h),math.floor(x0*w):math.ceil(x1*w)]=True
    # Conservative: even subpixel image-edge intersections count as clipped.
    if not visible_part and (math.floor(x0*w)==0 or math.floor(y0*h)==0 or math.ceil(x1*w)==w or math.ceil(y1*h)==h):return fail('feature_touches_pixel_boundary')
    associated=ps&box
    if associated.sum()<24 or associated.sum()/box.sum()<.5:return fail('feature_not_on_parent_surface')
    rr,cc,labels=_components(depth,k,box,crop_origin);counts=np.bincount(labels[ps[rr,cc]],minlength=int(labels.max())+1) if len(labels) else np.array([])
    if not len(counts) or counts.max()<24:return fail('feature_surface_missing')
    winner=int(counts.argmax());sizes=np.bincount(labels)
    if any(n>=24 for i,n in enumerate(sizes) if i!=winner):return fail('competing_feature_surface',component_sizes=sizes.tolist())
    selected=labels==winner; yy,xx=rr[selected],cc[selected];z=depth[yy,xx]
    if selected.sum()/box.sum()<.5:return fail('feature_surface_not_dominant')
    pts=np.column_stack(((xx+crop_origin[0]-k[0,2])*z/k[0,0],(yy+crop_origin[1]-k[1,2])*z/k[1,1],z));world=pts@R.T+t
    xyz=np.median(world,axis=0).tolist()
    return dict(supported=True,reason='measured_part_geometry',basis='parent_feature_registered_depth',
        parent=pc,parent_surface=pdiag,feature_pixels=int(selected.sum()),feature_fraction=float(selected.sum()/box.sum()),
        feature_location=dict(x_m=xyz[0],y_m=xyz[1],z_m=xyz[2],frame_id=world_frame,
            image_stamp_ns=int(image_stamp_ns),depth_stamp_ns=int(depth_stamp_ns),supported_pixels=int(selected.sum()),
            basis='registered_depth_requested_feature_component'))
