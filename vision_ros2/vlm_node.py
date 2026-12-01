#!/usr/bin/env python3

import rclpy
import gc
import time
import json
import numpy as np
from vision_ros2.text_evidence import visual_prompt, ground_text_region, reconcile_text_verdict, normalize_text_boxes
import torch
from collections import deque
from pathlib import Path
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time
from vision_ros2.inspection_capture import save_capture, finish_capture
from threading import Lock
from vision_ros2.vlm.ollama import query_budget_scope, query_deadline
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from vision_ros2.candidate_grounding import candidate_spec, depth_array, grounded_crop, synchronized_pair
from teaming_msgs.srv import Query

from vision_ros2.utils import decode_img_msg
from vision_ros2.vlm.vlm import VLMWrapper

from functools import partial

class RobotBookKeeper:

    def __init__(self, parent_vlm_node: Node, robot_id: int, robot_name: str):

        self._parent_vlm_node = parent_vlm_node
        self._robot_id = robot_id
        self._robot_name = robot_name
        self._latest_img = None
        self._latest_depth = None
        self._frames = deque(maxlen=15)
        self._depth_frames = deque(maxlen=15)
        self._camera_info = None
        # Explicit registered-depth topics; absolute paths are shared hardware inputs.
        def topic(value):
            return value if value.startswith('/') else f'/{robot_name}/{value}'
        for parameter, msg_type, field in (
                ('inspection_depth_topic', Image, '_latest_depth'),
                ('inspection_camera_info_topic', CameraInfo, '_camera_info')):
            name = parent_vlm_node.get_parameter(parameter).value
            if name:
                parent_vlm_node.create_subscription(msg_type, topic(name),
                    lambda msg, field=field: self._store(field, msg), qos_profile_sensor_data)


        # Subscriber
        book_keeper_cbk = ReentrantCallbackGroup()
        _img_cbk_partial = partial(self._parent_vlm_node._img_cbk, robot_id=self._robot_id)
        self._img_sub = self._parent_vlm_node.create_subscription(
            Image, topic(self._parent_vlm_node._color_sub_topic), _img_cbk_partial, qos_profile_sensor_data, callback_group=book_keeper_cbk
        )
        self._parent_vlm_node.get_logger().info(f"RobotBookKeeper for robot {self._robot_name} initialized with robot_id {self._robot_id} for {self._parent_vlm_node._vlm_node_name}")

    def _store(self, field, msg):
        setattr(self, field, msg)
        if field == '_latest_depth': self._depth_frames.append(msg)


class VLMInferNode(Node):
    def __init__(self):
        super().__init__("vlm_node")

        self.declare_parameter('inspection_capture_dir', str(Path.home() / 'data/vlm-inspections'))
        self._capture_dir = self.get_parameter('inspection_capture_dir').value
        self._capture_tf = Buffer()
        self._capture_listener = TransformListener(self._capture_tf, self)
        self.declare_parameter("vlm_model", "llava-hf/vip-llava-7b-hf")
        model = self.get_parameter("vlm_model").get_parameter_value().string_value
        self.declare_parameter('vlm_backend', 'local')
        self.declare_parameter('vlm_base_url', '')
        self._backend = self.get_parameter('vlm_backend').value
        self._base_url = self.get_parameter('vlm_base_url').value
        self.declare_parameter('vlm_ollama_timeout_s', 90.0)
        from vision_ros2.vlm.ollama import validated_timeout
        self._ollama_timeout_s = validated_timeout(self.get_parameter('vlm_ollama_timeout_s').value)
        self.declare_parameter('vlm_ollama_keep_alive_s', 300)
        self._ollama_keep_alive_s = self.get_parameter('vlm_ollama_keep_alive_s').value
        self.declare_parameter('vlm_codex_timeout_s', 90.0)
        from vision_ros2.vlm.codex_cli import validated_codex_timeout
        self._codex_timeout_s = validated_codex_timeout(self.get_parameter('vlm_codex_timeout_s').value)
        if self._backend not in ('local', 'ollama', 'codex'):
            raise ValueError('vlm_backend must be local, ollama or codex')

        self.declare_parameter("vlm_quantization", "4bit")
        quantization = self.get_parameter("vlm_quantization").value

        self.declare_parameter("vlm_device", "cuda")
        device = self.get_parameter("vlm_device").value
        self.declare_parameter('vlm_gpu_memory_fraction', 1.0)
        fraction = float(self.get_parameter('vlm_gpu_memory_fraction').value)
        if not 0 < fraction <= 1:
            raise ValueError('vlm_gpu_memory_fraction must be in (0, 1]')
        if device != 'cpu' and self._backend == 'local':
            torch.cuda.set_per_process_memory_fraction(fraction, device=0)
        self.declare_parameter('vlm_unload_after_query', False)
        self._unload_after_query = self.get_parameter('vlm_unload_after_query').value

        self.declare_parameter("vlm_load_on_demand", True)
        load_on_demand = self.get_parameter("vlm_load_on_demand").value
        self.declare_parameter("vlm_cpu_fallback_on_oom", True)
        self._cpu_fallback_on_oom = self.get_parameter("vlm_cpu_fallback_on_oom").value
        self.declare_parameter("vlm_cpu_threads", 8)
        self._cpu_threads = int(self.get_parameter("vlm_cpu_threads").value)
        if self._cpu_threads < 1:
            raise ValueError("vlm_cpu_threads must be positive")

        self.declare_parameter("names_of_robots", ["warty", "wanda", "wilbur", "wendy"]) #TODO(Ankit): This needs to be param set in launch file
        robot_names = self.get_parameter("names_of_robots").value

        self.declare_parameter('inspection_depth_topic', '')
        self.declare_parameter('inspection_camera_info_topic', '')
        self.declare_parameter('instance_weights', '')
        self.declare_parameter('inspection_scene_context', False)
        self._inspection_scene_context = bool(self.get_parameter('inspection_scene_context').value)
        self.declare_parameter('instance_device', 'cpu')
        self._instance_segmenter = None
        # Navigation can change the visible surface substantially. Keep measured
        # same-track updates rather than comparing only to the dispatch image.
        from vision_ros2.instance_reference import InstanceReferenceHistory
        self._instance_references = InstanceReferenceHistory()
        self.declare_parameter('inspection_vehicle_instances_topic', '/semantic_graph/vehicle_instances')
        instance_topic = self.get_parameter('inspection_vehicle_instances_topic').value
        if instance_topic:
            self._instance_reference_subscription = self.create_subscription(
                String, instance_topic, self._instance_reference_cbk, 10)
        self.declare_parameter("vlm_color_sub_topic", "multisense_front/color/image_raw")
        self._color_sub_topic = self.get_parameter("vlm_color_sub_topic").value

        self.declare_parameter("vlm_node_name", "vlm_node")
        self._vlm_node_name = self.get_parameter("vlm_node_name").value

        self.declare_parameter("vlm_profile", False)
        self._profile = self.get_parameter("vlm_profile").value
        self._vlm_config = (model, quantization, device)
        self._vlm_lock = Lock()
        self._inference_lock = Lock()
        self._vlm = None
        if not load_on_demand:
            self._ensure_vlm()

        self._robot_book_keepers = [RobotBookKeeper(parent_vlm_node=self, robot_id=robot_id, robot_name=robot_name) for robot_id, robot_name in enumerate(robot_names)]

        # self._latest_img = None

        # sub_cbk = ReentrantCallbackGroup()
        # self._img_sub = self.create_subscription(
        #     Image, "~/image_raw", self._img_cbk, 1, callback_group=sub_cbk
        # )

        query_service_cbk = ReentrantCallbackGroup()

        self._query_scene = self.create_service(
            Query, f"/{self._vlm_node_name}/query_scene", self._query_scene, callback_group=query_service_cbk
        )

        self.get_logger().info(f"{self._vlm_node_name} initialized with service /{self._vlm_node_name}/query_scene")

    def _instance_reference_cbk(self, message):
        try:
            self._instance_references.observe(json.loads(message.data), self.get_clock().now().nanoseconds)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            self.get_logger().warning('Vehicle reference update rejected: ' + str(exc))

    def _img_cbk(self, img: Image, robot_id: int) -> None:
        # self._latest_img = decode_img_msg(img)
        self._robot_book_keepers[robot_id]._latest_img = decode_img_msg(img)
        self._robot_book_keepers[robot_id]._latest_frame = (
            self._robot_book_keepers[robot_id]._latest_img,
            img.header.stamp.sec * 1000000000 + img.header.stamp.nanosec, time.monotonic(), img.header.frame_id)
        book = self._robot_book_keepers[robot_id]
        if not hasattr(book, '_frames'): book._frames = deque(maxlen=15)
        book._frames.append(book._latest_frame)

    def _ensure_vlm(self) -> VLMWrapper:
        with self._vlm_lock:
            if self._vlm is None:
                model, quantization, device = self._vlm_config
                if device == 'cpu' and self._backend == 'local':
                    torch.set_num_threads(self._cpu_threads)
                started = time.monotonic()
                self.get_logger().info(
                    "Loading terminal-verification VLM "
                    f"model={model} quantization={quantization} device={device}"
                )
                if self._backend == 'codex':
                    from vision_ros2.vlm.codex_cli import CodexVision
                    self._vlm = CodexVision(model, timeout_s=self._codex_timeout_s)
                elif self._backend == 'ollama':
                    from vision_ros2.vlm.ollama import OllamaVision
                    self._vlm = OllamaVision(model, self._base_url, keep_alive_s=self._ollama_keep_alive_s,
                        timeout_s=self._ollama_timeout_s,
                        progress=lambda data: self.get_logger().info('Ollama progress: ' + json.dumps(data)))
                else:
                    self._vlm = VLMWrapper(model, quantization=quantization, device=device)
                    self._vlm.model.profile = self._profile
                self.get_logger().info(f'VLM ready: load_s={time.monotonic()-started:.2f} device={device} cpu_threads={self._cpu_threads}')
        return self._vlm

    @query_budget_scope
    def _query_scene(
        self, query_request: Query.Request, query_response: Query.Response
    ) -> Query.Response:
        
        # if self._latest_img is None:
        #     query_response.success = False
        #     query_response.answer = "VLM could not recieve image. Response is unknown"
        #     return query_response

        # query = f"{query_request.query}. And why? Provide a brief explaination with details in 25 words or less."
        # self.get_logger().info(f"sending query: {query}")

        # msg = self._vlm.open_query(prompt=query, image=self._latest_img)

        # parsed = msg.split(query)[-1].strip()
        # self.get_logger().info(f"vlm response: {[parsed]}")

        # query_response.success = True
        # query_response.answer = parsed
        # return query_response
        # self.get_logger().info("----------------------------------------------------------------------")
        # self.get_logger().info("----------------------------------------------------------------------")
        # self.get_logger().info(f"Received query request from robot: {query_request.robot_name} with query: {query_request.query}")
        # self.get_logger().info("----------------------------------------------------------------------")
        # self.get_logger().info("----------------------------------------------------------------------")
        
        if query_request.query.startswith(('SCENE_OBSERVATION_', 'LOCALIZE_CUE_')):
            query_response.success = False
            query_response.answer = 'VLM exploration was removed; use RADIO bearings. Target verification remains available.'
            return query_response
        query_robot_name = query_request.robot_name.strip("'\"")

        for robot_book in self._robot_book_keepers:
            if query_robot_name == robot_book._robot_name:
                if robot_book._latest_img is None:
                    query_response.success = False
                    query_response.answer = f"VLM could not recieve image from robot {robot_book._robot_name}. Response is unknown"
                    return query_response

                capture = None
                grounding = None
                synchronized_depth = None
                depth_evidence = None
                image = robot_book._latest_img
                if query_request.query.startswith(('MISSION_VERIFICATION_V1\n', 'MISSION_VERIFICATION_V2\n')):
                    frame = getattr(robot_book, '_latest_frame', None)
                    if (query_request.query.startswith('MISSION_VERIFICATION_V2\n')
                            and getattr(robot_book, '_frames', None) and getattr(robot_book, '_depth_frames', None)):
                        try:
                            target_frame = candidate_spec(query_request.query)['frame_id']
                            def transforms_ready(rgb, depth):
                                stamp = depth.header.stamp
                                return self._capture_tf.can_transform(target_frame, rgb[3],
                                    Time(nanoseconds=stamp.sec*10**9+stamp.nanosec))
                            # This executor is serial: waiting here cannot deliver a
                            # newer TF callback. Use an already transformed pair.
                            frame, synchronized_depth = synchronized_pair(robot_book._frames,
                                robot_book._depth_frames, accept_pair=transforms_ready)
                        except ValueError as exc:
                            query_response.success = False
                            query_response.answer = 'Candidate grounding unavailable: ' + str(exc)
                            return query_response
                    if (frame is None or time.monotonic() - frame[2] > 2.
                            or abs(self.get_clock().now().nanoseconds - frame[1]) > 2_000_000_000):
                        query_response.success = False
                        query_response.answer = 'Mission verification unavailable: stale image'
                        return query_response
                    image = frame[0]
                    self.get_logger().info('VLM capture ' + json.dumps(dict(
                        image_stamp_ns=frame[1], camera_frame=frame[3] if len(frame) > 3 else None,
                        age_s=time.monotonic()-frame[2])))
                    metadata = dict(image_stamp_ns=frame[1], camera_frame=frame[3],
                                    robot=robot_book._robot_name, query=query_request.query,
                                    target_requirements=query_request.query.split('Verify only these visible target requirements: ')[-1].split('\n')[0],
                                    model=self._vlm_config[0], backend=self._backend)
                    try:
                        tf = self._capture_tf.lookup_transform(f'{robot_book._robot_name}/odom',
                            f'{robot_book._robot_name}/base_link', Time(nanoseconds=frame[1]))
                        p,q=tf.transform.translation,tf.transform.rotation
                        metadata['capture_pose'] = dict(frame_id=tf.header.frame_id,
                            position=[p.x,p.y,p.z], quaternion_xyzw=[q.x,q.y,q.z,q.w])
                    except Exception as exc:
                        metadata['capture_pose'] = None
                        metadata['pose_error'] = str(exc)
                    if query_request.query.startswith('MISSION_VERIFICATION_V2\n'):
                        try:
                            spec = candidate_spec(query_request.query)
                            depth_msg, info = synchronized_depth or robot_book._latest_depth, robot_book._camera_info
                            if depth_msg is None or info is None:
                                raise ValueError('Registered depth and camera info topics must be configured')
                            depth_ns = depth_msg.header.stamp.sec*10**9 + depth_msg.header.stamp.nanosec
                            if abs(depth_ns-frame[1]) > 50_000_000:
                                raise ValueError('Registered RGB/depth timestamps differ by more than 50 ms')
                            if (depth_msg.header.frame_id != frame[3] or info.header.frame_id != frame[3]
                                    or info.width != depth_msg.width or info.height != depth_msg.height):
                                raise ValueError('Registered RGB/depth/CameraInfo frames or sizes disagree')
                            tf = self._capture_tf.lookup_transform(spec['frame_id'], frame[3], Time(nanoseconds=depth_ns))
                            q, p = tf.transform.rotation, tf.transform.translation
                            rotation = Rotation.from_quat([q.x,q.y,q.z,q.w]).as_matrix()
                            translation = [p.x,p.y,p.z]
                            measured_depth = depth_array(depth_msg)
                            depth_evidence = dict(depth_m=measured_depth,
                                intrinsics=np.asarray(info.k).reshape(3,3),
                                world_from_camera_rotation=rotation,
                                world_from_camera_translation=np.asarray(translation),
                                depth_stamp_ns=np.int64(depth_ns), image_stamp_ns=np.int64(frame[1]),
                                world_frame_id=np.asarray(spec['frame_id']),
                                camera_frame_id=np.asarray(frame[3]))
                            selected_instance = None
                            candidate_mask = None
                            if spec.get('vehicle_required'):
                                from vision_ros2.vehicle_instances import (VehicleSegmenter, observations,
                                    select_instance, instance_crop, CandidateMatchError)
                                references = getattr(self, '_instance_references', None)
                                if references is not None:
                                    spec, reference_diagnostic = references.refresh(spec, frame[1])
                                    metadata['instance_reference'] = reference_diagnostic
                                if getattr(self, '_instance_segmenter', None) is None:
                                    self._instance_segmenter = VehicleSegmenter(self.get_parameter('instance_weights').value,
                                        self.get_parameter('instance_device').value)
                                detections = self._instance_segmenter(image)
                                instances = observations(image, measured_depth, info.k, rotation, translation, detections)
                                try:
                                    selected_instance = select_instance(spec, instances)
                                except CandidateMatchError as exc:
                                    metadata['instance_matching'] = exc.diagnostics
                                    # Segmentation is an aid to verification, not
                                    # the mission judge. A measured map crop can
                                    # still be evaluated by the VLM. Never bypass
                                    # positive evidence of competing identities.
                                    if exc.reason != 'no_supported_vehicle':
                                        raise
                                    image, grounding, candidate_mask = grounded_crop(image, measured_depth,
                                        info.k, rotation, translation, spec, return_mask=True,
                                        scene_context=getattr(self, '_inspection_scene_context', False))
                                    grounding.update(method='registered_depth_support',
                                        instance_matching=exc.diagnostics,
                                        identity_unverified=bool(spec.get('visual_instance')))
                                else:
                                    image, bbox, quality = instance_crop(image, selected_instance, return_quality=True)
                                    x0, y0, x1, y1 = bbox
                                    candidate_mask = (selected_instance['mask'] & np.isfinite(measured_depth)
                                                      & (measured_depth > 0))[y0:y1, x0:x1]
                                    grounding = dict(candidate_id=spec['object_id'], bbox_xyxy=bbox,
                                        visual_instance_id=spec.get('visual_instance_id'),
                                        method='segmented_vehicle_registered_depth', label=selected_instance['label'],
                                        crop_quality=quality)
                                    if 'instance_reference' in metadata:
                                        grounding['instance_reference'] = metadata['instance_reference']
                            else:
                                image, grounding, candidate_mask = grounded_crop(image, measured_depth,
                                    info.k, rotation, translation, spec, return_mask=True,
                                    scene_context=getattr(self, '_inspection_scene_context', False))
                            metadata['candidate_grounding'] = grounding
                        except Exception as exc:
                            # Preserve the exact raw frame even when no model
                            # request can safely be formed. It is diagnostic
                            # evidence, not a VLM input or a verification result.
                            metadata.update(capture_kind='grounding_failure', grounding_error=str(exc))
                            try:
                                failed_capture = save_capture(self._capture_dir, frame[0], metadata,
                                                              depth_evidence=depth_evidence)
                                finish_capture(failed_capture, error=str(exc))
                                self.get_logger().warning(f'Grounding failure image: {failed_capture[0]}.png')
                            except Exception as capture_error:
                                self.get_logger().error(f'Grounding failure capture failed: {capture_error}')
                            query_response.success = False
                            query_response.answer = f'Candidate grounding unavailable: {exc}'
                            return query_response
                    try:
                        metadata['model_query'] = visual_prompt(query_request.query)
                        capture = save_capture(self._capture_dir, image, metadata, source_image=frame[0],
                                               depth_evidence=depth_evidence)
                        self.get_logger().info(f'Inspection image saved: {capture[0]}.png')
                    except Exception as exc:
                        query_response.success = False
                        query_response.answer = f'Inspection capture could not be recorded: {exc}'
                        return query_response
                query = (query_request.query if query_request.query.startswith(('MISSION_VERIFICATION_V1\n', 'MISSION_VERIFICATION_V2\n'))
                         else f"{query_request.query}. And why? Provide a brief explaination with details in 25 words or less.")
                self.get_logger().info(f"sending query: {query} for robot {robot_book._robot_name}")

                try:
                    # Geometry is consumed by code, not language inference. Large
                    # point clouds must not fill the model's context window.
                    # Qwen3-VL uses relative 0..1000 boxes (official grounding cookbook).
                    box_scale = 1000 if self._backend == 'ollama' and self._vlm_config[0].lower().startswith('qwen3-vl') else 1
                    model_query = visual_prompt(query, box_scale) if query.startswith(('MISSION_VERIFICATION_V1\n', 'MISSION_VERIFICATION_V2\n')) else query
                    from vision_ros2.visual_obligations import visible_part_policy
                    part_policy = visible_part_policy(query)
                    if grounding is not None:
                        from vision_ros2.text_evidence import candidate_view_prompt
                        model_query += candidate_view_prompt(grounding, box_scale, visible_part=part_policy)
                    if capture:
                        capture[1].update(model_query=model_query, model_box_coordinate_scale=box_scale)
                    msg = self._infer_serialized(model_query, image)
                except Exception as exc:
                    if capture:
                        try:
                            finish_capture(capture, error=str(exc))
                        except OSError as error:
                            self.get_logger().error(f'Inspection record failed: {error}')
                    self.get_logger().error(f"VLM inference failed: {exc}")
                    query_response.success = False
                    query_response.answer = f"VLM inference failed: {exc}"
                    return query_response

                parsed = (msg.strip() if query.startswith(('MISSION_VERIFICATION_V1\n', 'MISSION_VERIFICATION_V2\n'))
                          else msg.split(query)[-1].strip())
                self.get_logger().info(f"vlm response from robot {robot_book._robot_name}: {[parsed]}")
                if capture:
                    capture[1]['raw_model_answer'] = parsed

                if grounding is not None:
                    try:
                        payload = parsed.strip().removeprefix('```json').removesuffix('```').strip()
                        answer = json.loads(payload)
                        if not isinstance(answer, dict):
                            raise ValueError('Verification must return an object')
                        answer = normalize_text_boxes(answer, box_scale)
                        from vision_ros2.text_evidence import (association_clarification_needed,
                            association_clarification_prompt, normalize_candidate_association, consistent_verification)
                        answer = normalize_candidate_association(answer)
                        if (not grounding.get('identity_unverified')
                                and association_clarification_needed(answer, candidate_mask, visible_part=part_policy)):
                            # Exactly one retry of the same measured image. All
                            # localization/identity/text guards below still apply.
                            retry_query = model_query + association_clarification_prompt(answer, box_scale)
                            if capture:
                                capture[1]['association_clarification'] = dict(query=retry_query,
                                    reason='inconsistent_identity_or_candidate_association')
                            try:
                                retry_raw = self._infer_serialized(retry_query, image)
                                retry = json.loads(retry_raw.strip().removeprefix('```json').removesuffix('```').strip())
                                if not isinstance(retry, dict):
                                    raise ValueError('Clarification must return an object')
                                answer = normalize_candidate_association(normalize_text_boxes(retry, box_scale))
                                if capture:
                                    capture[1]['association_clarification']['raw_model_answer'] = retry_raw
                            except Exception as exc:
                                # Retain the original inconclusive result if the
                                # model/server cannot resolve its association.
                                if capture:
                                    capture[1]['association_clarification']['error'] = str(exc)
                        if '\nREQUIRE_READABLE_TEXT=true' in query and not grounding.get('identity_unverified'):
                            text_mask = candidate_mask
                            if grounding.get('depth_association') == 'map_support_not_instance_identity':
                                from vision_ros2.candidate_grounding import candidate_surface_support
                                left, top, right, bottom = grounding['bbox_xyxy']
                                text_mask, surface = candidate_surface_support(answer, candidate_mask,
                                    measured_depth[top:bottom, left:right], info.k, (left, top))
                                grounding['text_surface'] = surface
                            grounding['text_map_support'] = ground_text_region(answer, candidate_mask)
                            answer = self._verify_text_reading(answer, model_query, image,
                                candidate_mask, box_scale, capture, text_mask=text_mask)
                        answer = consistent_verification(answer, visible_part=part_policy)
                        # The model's own view before grounding overrides; used
                        # only for clipped-object centering advice.
                        model_view = dict(answer)
                        if candidate_mask is not None:
                            from vision_ros2.text_evidence import localized_candidate
                            grounding['candidate_localization'] = localized_candidate(answer, candidate_mask)
                            if part_policy and answer.get('verdict') == 'satisfied':
                                from vision_ros2.feature_grounding import localize_visible_part
                                left,top,right,bottom=grounding['bbox_xyxy']
                                grounding['candidate_localization'] = localize_visible_part(answer, candidate_mask,
                                    measured_depth[top:bottom,left:right], info.k, rotation, translation,
                                    crop_origin=(left,top), world_frame=spec['frame_id'],
                                    image_stamp_ns=frame[1], depth_stamp_ns=depth_ns,
                                    candidate_kind=spec.get('candidate_kind', 'object'))
                            elif (grounding.get('crop_quality',{}).get('uses_scene_context')
                                    and grounding.get('depth_association') == 'map_support_not_instance_identity'):
                                from vision_ros2.text_evidence import contextual_localization
                                left,top,right,bottom=grounding['bbox_xyxy']
                                if answer.get('verdict') == 'satisfied':
                                    from vision_ros2.feature_grounding import (
                                        scene_entity_visible, localize_requested_feature)
                                    localization = scene_entity_visible(answer, candidate_mask.shape)
                                    if localization['supported'] and answer.get('localization_kind') == 'object_part':
                                        localization = localize_requested_feature(answer, candidate_mask,
                                            measured_depth[top:bottom,left:right], info.k, rotation, translation,
                                            crop_origin=(left,top), world_frame=spec['frame_id'],
                                            image_stamp_ns=frame[1], depth_stamp_ns=depth_ns)
                                    elif localization['supported']:
                                        localization = contextual_localization(answer,candidate_mask,
                                            measured_depth[top:bottom,left:right],info.k,(left,top))
                                    grounding['candidate_localization'] = localization
                                else:
                                    # Visible wrong identities still supply negative feedback.
                                    grounding['candidate_localization']=contextual_localization(answer,candidate_mask,
                                        measured_depth[top:bottom,left:right],info.k,(left,top))
                            if not grounding['candidate_localization']['supported']:
                                answer.update(verdict='unknown', candidate_match=False, view_adequacy='inadequate')
                        if answer.get('candidate_match') is not True or answer.get('view_adequacy') != 'adequate':
                            answer.update(verdict='unknown')
                        # Grounding is supplied by measured depth, never by the model.
                        if grounding.get('identity_unverified'):
                            answer.update(verdict='unknown', candidate_match=False,
                                          view_adequacy='unknown')
                        if '\nREQUIRE_READABLE_TEXT=true' in query:
                            if not grounding.get('identity_unverified'):
                                answer = reconcile_text_verdict(answer)
                            grounding['text_region'] = ground_text_region(answer,
                                text_mask if not grounding.get('identity_unverified') else candidate_mask)
                            if not grounding['text_region']['supported'] and answer.get('verdict') == 'satisfied':
                                answer.update(verdict='unknown')
                        if '\nREQUIRE_PLATE_VIEW=true' in query:
                            try:
                                from vision_ros2.vehicle_instances import plate_surface
                                if selected_instance is None:
                                    raise ValueError('Plate verification requires a segmented vehicle')
                                surface = plate_surface(answer, grounding['bbox_xyxy'], selected_instance['mask'],
                                    measured_depth, info.k, rotation, translation)
                                grounding['plate_surface'] = surface
                                if not surface['readable_geometry'] and '\nREQUIRE_READABLE_TEXT=true' in query:
                                    answer.update(verdict='unknown', view_adequacy='inadequate')
                            except (ValueError, TypeError) as exc:
                                answer.update(verdict='unknown', view_adequacy='inadequate', plate_geometry_error=str(exc))
                        from vision_ros2.visual_obligations import enforce
                        answer = enforce(query, answer)  # Final additive gate: never promotes prior unknown.
                        from vision_ros2.view_centering import centering_hint
                        hint = centering_hint(answer, grounding, candidate_mask, measured_depth,
                            info.k, rotation, translation, metadata.get('capture_pose'),
                            world_frame=spec['frame_id'], image_stamp_ns=frame[1],
                            depth_stamp_ns=depth_ns, model_answer=model_view)
                        if hint is not None:
                            grounding['centering_observation'] = hint
                        from vision_ros2.decision_reason import decision_summary
                        answer['decision'] = decision_summary(answer, model_view, grounding)
                        answer['grounding'] = grounding
                        parsed = json.dumps(answer)
                    except (TypeError, ValueError):
                        parsed = json.dumps(dict(verdict='unknown', candidate_match=False,
                            view_adequacy='unknown', evidence='Malformed verification response', grounding=grounding))
                from vision_ros2.visual_obligations import MARKER, enforce
                if any(line.startswith(MARKER) for line in query.splitlines()):
                    try:
                        parsed = json.dumps(enforce(query, json.loads(parsed)))
                    except (ValueError, TypeError, AttributeError):
                        parsed = json.dumps(dict(verdict='unknown', evidence='Malformed visual obligation response'))
                if capture:
                    try:
                        finish_capture(capture, answer=parsed)
                    except OSError as exc:
                        query_response.success = False
                        query_response.answer = f'Inspection answer could not be recorded: {exc}'
                        return query_response
                query_response.success = True
                query_response.answer = parsed
                return query_response
        
        # Handle case where robot_name is not found
        self.get_logger().info(
            f"Robot name '{query_robot_name}' in request not found in VLM node's list of robots."
        )
        query_response.success = False
        query_response.answer = f"Robot '{query_robot_name}' not recognized by VLM node."
        return query_response

    def _verify_text_reading(self, answer, model_query, image, mask, box_scale, capture, text_mask=None):
        from vision_ros2.text_evidence import (focused_text_view, text_detail_prompt,
            text_consistency_needed, reconcile_text_checks, TEXT_CONSISTENCY_CHECK,
            normalize_candidate_association, text_in_detail)
        metadata = None
        def parse(raw):
            value = json.loads(raw.strip().removeprefix('```json').removesuffix('```').strip())
            if not isinstance(value, dict):
                raise ValueError('Text verification must return an object')
            value = normalize_candidate_association(normalize_text_boxes(value, box_scale))
            if metadata is not None and not text_in_detail(value, metadata, image.shape):
                value.update(verdict='unknown', readable_text='')
                value.setdefault('text_observation', {}).update(status='unreadable', transcription='')
            return value
        detail = focused_text_view(answer, image, mask, text_mask) if self._backend == 'ollama' else None
        detail_image = None
        query = model_query
        try:
            if detail is not None:
                from PIL import Image as PILImage
                detail_image, metadata = detail
                query += text_detail_prompt(metadata, box_scale)
                if capture:
                    path = capture[0].with_name(capture[0].name+'_text_detail').with_suffix('.png')
                    PILImage.fromarray(detail_image).save(path)
                    capture[1]['text_detail_check'] = dict(metadata, image_path=str(path), query=query,
                        basis='context response supplies localization only, never a proposed transcription')
                raw = self._infer_serialized(query, image, detail_image=detail_image)
                focused = parse(raw)
                if capture:
                    capture[1]['text_detail_check']['raw_model_answer'] = raw
                if not text_consistency_needed(focused, mask, text_mask):
                    # A detail image cannot manufacture missing identity or text.
                    return reconcile_text_checks(answer, {}, mask, text_mask)
                answer = focused
            if not text_consistency_needed(answer, mask, text_mask):
                return answer
            retry_query = query + TEXT_CONSISTENCY_CHECK
            if capture:
                capture[1]['text_consistency_check'] = dict(query=retry_query, first_answer=answer,
                    reason='two_unprimed_readings_required', uses_detail=detail_image is not None)
            raw = (self._infer_serialized(retry_query, image) if detail_image is None else
                   self._infer_serialized(retry_query, image, detail_image=detail_image))
            result = reconcile_text_checks(answer, parse(raw), mask, text_mask)
            if detail_image is not None:
                result['text_consistency']['basis'] = 'two_unprimed_queries_same_context_and_detail; not independent ground truth'
            if capture:
                capture[1]['text_consistency_check']['raw_model_answer'] = raw
            return result
        except Exception as exc:
            result = reconcile_text_checks(answer, {}, mask, text_mask)
            result['text_consistency']['status'] = 'unavailable'
            if capture:
                capture[1].setdefault('text_consistency_check', {})['error'] = str(exc)
            return result

    def _infer_serialized(self, prompt, image, detail_image=None):
        if self._backend == 'ollama' and getattr(self, '_ollama_timeout_s', 90.) == 180.:
            query_deadline()  # Queue time also consumes the shared 180-second budget.
        queued = time.monotonic()
        with self._inference_lock:
            self.get_logger().info(f'VLM queue_wait_s={time.monotonic()-queued:.3f}')
            try:
                return self._infer_with_fallback(prompt, image, detail_image)
            finally:
                if (self._backend != 'codex' and getattr(self, '_unload_after_query', False)
                        and self._vlm_config[2] != 'cpu'):
                    self._vlm = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    self.get_logger().info('Released VLM GPU model after query')

    def _infer_with_fallback(self, prompt, image, detail_image=None):
        # Serialize loading AND generation across all robot service callbacks.
        kwargs = dict(prompt=prompt, image=image)
        if self._backend == 'ollama' and getattr(self, '_ollama_timeout_s', 90.) == 180.:
            kwargs['absolute_deadline'] = query_deadline()
        if detail_image is not None:
            kwargs['detail_image'] = detail_image
        if self._backend == 'codex':
            started = time.monotonic()
            self.get_logger().info('Codex vision generation started')
            answer = self._ensure_vlm().open_query(**kwargs)
            self.get_logger().info(f'Codex vision generation finished: generation_s={time.monotonic()-started:.2f}')
            return answer
        with torch.inference_mode():
            try:
                model = self._ensure_vlm()
                started = time.monotonic()
                self.get_logger().info('VLM generation started')
                answer = model.open_query(**kwargs)
                self.get_logger().info(f'VLM generation finished: generation_s={time.monotonic()-started:.2f}')
                return answer
            except torch.cuda.OutOfMemoryError:
                if not self._cpu_fallback_on_oom or self._vlm_config[2] == "cpu":
                    raise
                self.get_logger().warning(
                    "CUDA OOM: releasing VLM GPU weights and retrying on CPU. "
                    "CPU inference is slower; subsequent queries stay on CPU."
                )
            # Outside the except block so the traceback no longer retains
            # partially loaded weights or generation tensors.
            self._vlm = None
            gc.collect()
            torch.cuda.empty_cache()
            model, quantization, _ = self._vlm_config
            self._vlm_config = (model, quantization, "cpu")
            return self._ensure_vlm().open_query(**kwargs)

def main(args=None):
    rclpy.init(args=args)

    node = VLMInferNode()
    # Inference is already serial. MultiThreadedExecutor's spin/worker contention
    # inflated a 16-token GPU request from 1.84 s to 70.65 s on the simulator host.
    # Subscription depth=1 retains the latest pending image during generation.
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    stop_codex = None
    if node._backend == 'codex':
        from vision_ros2.codex_bridge import stop_owned_calls
        stop_codex = stop_owned_calls
        node.context.on_shutdown(stop_codex)
    try:
        executor.spin()
    finally:
        if stop_codex is not None:
            stop_codex()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
