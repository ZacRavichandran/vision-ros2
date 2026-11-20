"""Zero ROS time means latest TF, which cannot ground a captured instance."""
from types import SimpleNamespace as S
from unittest.mock import Mock
from vision_ros2.vehicle_instance_node import VehicleInstanceNode


def test_zero_capture_stamp_does_not_use_latest_tf():
    msg=S(header=S(stamp=S(sec=0,nanosec=0)))
    node=S(rgb=[msg],depth=[msg],info=object(),frame_id='odom',
           tracker=S(last_stamp=-1,update=Mock()),tf=Mock(),last_error='',
           get_clock=lambda:S(now=lambda:S(nanoseconds=0)),get_logger=Mock())
    VehicleInstanceNode.process(node)
    node.tf.lookup_transform.assert_not_called()
    node.tracker.update.assert_not_called()
    assert 'timestamps must be positive' in node.last_error


def test_newest_frame_ahead_of_tf_uses_previous_synchronized_capture():
    from unittest.mock import patch
    import numpy as np
    def message(ns):
        return S(header=S(stamp=S(sec=1,nanosec=ns),frame_id='camera'),width=4,height=4)
    earlier,later=message(100_000_000),message(200_000_000)
    tf=Mock()
    tf.can_transform.side_effect=lambda frame,camera,stamp:stamp.nanoseconds<=1_198_000_000
    tf.lookup_transform.return_value=S(transform=S(translation=S(x=0,y=0,z=0),rotation=S(x=0,y=0,z=0,w=1)))
    node=S(rgb=[earlier,later],depth=[earlier,later],info=S(header=earlier.header,width=4,height=4,k=np.eye(3).ravel()),
        frame_id='odom',tracker=S(last_stamp=0,session='test',update=Mock(return_value=[])),tf=tf,last_error='',
        get_clock=lambda:S(now=lambda:S(nanoseconds=1_200_000_000)),get_logger=Mock(),segment=Mock(return_value=[]),pub=Mock())
    with patch('vision_ros2.vehicle_instance_node.decode_img_msg',return_value=np.zeros((4,4,3),np.uint8)), \
         patch('vision_ros2.vehicle_instance_node.depth_array',return_value=np.ones((4,4))), \
         patch('vision_ros2.vehicle_instance_node.observations',return_value=[]):
        VehicleInstanceNode.process(node)
    assert node.last_error==''
    assert tf.lookup_transform.call_args.args[2].nanoseconds==1_100_000_000
    node.tracker.update.assert_called_once_with([],1_100_000_000)
