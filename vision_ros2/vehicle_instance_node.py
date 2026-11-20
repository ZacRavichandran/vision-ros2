"""Low-rate vehicle instance evidence. Publishes observations, never commands."""
from collections import deque
import json
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String, Bool
from tf2_ros import Buffer, TransformListener
from .candidate_grounding import depth_array, synchronized_pair
from .task_grounding import rotation_matrix
from .utils import decode_img_msg
from .vehicle_instances import VehicleSegmenter, InstanceTracker, observations


def stamp(message):
    return message.header.stamp.sec*10**9+message.header.stamp.nanosec


class VehicleInstanceNode(Node):
    def __init__(self):
        super().__init__('vehicle_instance_node')
        for name,value in dict(instance_weights='',instance_device='cpu',instance_period_s=1.,
                rgb_topic='/zed/zed_node/rgb/image_rect_color',
                depth_topic='/zed/zed_node/depth/depth_registered',
                camera_info_topic='/zed/zed_node/depth/camera_info',frame_id='odom',
                output_topic='/semantic_graph/vehicle_instances').items():
            self.declare_parameter(name,value)
        self.segment=VehicleSegmenter(self.get_parameter('instance_weights').value,
                                     self.get_parameter('instance_device').value)
        self.tracker=InstanceTracker();self.rgb=deque(maxlen=15);self.depth=deque(maxlen=15);self.info=None
        self.frame_id=self.get_parameter('frame_id').value
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.create_subscription(Image,self.get_parameter('rgb_topic').value,self._rgb,qos_profile_sensor_data)
        self.create_subscription(Image,self.get_parameter('depth_topic').value,self._depth,qos_profile_sensor_data)
        self.create_subscription(CameraInfo,self.get_parameter('camera_info_topic').value,self._info,qos_profile_sensor_data)
        self.create_subscription(Bool,'/occ_map/reset_map',self._reset,10)
        self.pub=self.create_publisher(String,self.get_parameter('output_topic').value,1)
        period=float(self.get_parameter('instance_period_s').value)
        if not np.isfinite(period) or period<=0:raise ValueError('instance_period_s must be positive')
        self.create_timer(period,self.process)
        self.last_error=''

    # rclpy inspects callback signatures; built-in deque.append has no signature.
    def _rgb(self,msg):self.rgb.append(msg)
    def _depth(self,msg):self.depth.append(msg)
    def _info(self,msg):self.info=msg
    def _reset(self,msg):
        if msg.data:self.tracker.reset();self.rgb.clear();self.depth.clear()

    def process(self):
        if not self.rgb or not self.depth or self.info is None:return
        frame=self.frame_id
        try:
            candidates=[(m,stamp(m)) for m in self.rgb if stamp(m)>self.tracker.last_stamp]
            if not candidates:return
            def transforms_ready(candidate, depth):
                rgb, ns = candidate
                # Leave invalid timestamps to the explicit check below.
                return ns <= 0 or self.tf.can_transform(frame, rgb.header.frame_id,
                    Time(nanoseconds=ns))
            (rgb,ns),depth=synchronized_pair(candidates,self.depth, accept_pair=transforms_ready)
            if ns <= 0 or stamp(depth) <= 0:
                raise ValueError('Capture timestamps must be positive; zero requests latest TF')
            if not 0 <= self.get_clock().now().nanoseconds-ns <= 2_000_000_000:
                raise ValueError('stale RGB')
            info=self.info
            if (abs(stamp(depth)-ns)>50_000_000 or depth.header.frame_id!=rgb.header.frame_id
                    or info.header.frame_id!=rgb.header.frame_id
                    or (info.width,info.height)!=(rgb.width,rgb.height)):
                raise ValueError('RGB/depth calibration or synchronization mismatch')
            tf=self.tf.lookup_transform(frame,rgb.header.frame_id,Time(nanoseconds=ns)).transform
            q,p=tf.rotation,tf.translation
            rotation=rotation_matrix([q.x,q.y,q.z,q.w]);translation=[p.x,p.y,p.z]
            image=decode_img_msg(rgb);depth=depth_array(depth)
            started=time.monotonic()
            obs=observations(image,depth,info.k,rotation,translation,self.segment(image))
            current=self.tracker.update(obs,ns)
            message=dict(schema='bridge_vehicle_instances_v1',frame_id=frame,stamp_ns=ns,
                         tracker_session=self.tracker.session,instances=current,
                         inference_s=time.monotonic()-started)
            self.pub.publish(String(data=json.dumps(message,allow_nan=False)))
            self.last_error=''
        except Exception as exc:
            if str(exc)!=self.last_error:self.get_logger().warning('Instance evidence unavailable: '+str(exc))
            self.last_error=str(exc)


def main():
    rclpy.init();node=VehicleInstanceNode()
    try:rclpy.spin(node)
    finally:node.destroy_node();rclpy.try_shutdown()
