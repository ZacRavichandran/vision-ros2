"""Exercise subscription registration without DDS or model downloads."""
import inspect
from types import SimpleNamespace
from unittest.mock import Mock

from sensor_msgs.msg import Image
from vision_ros2 import vehicle_instance_node as module


def test_constructor_registers_inspectable_image_callbacks(monkeypatch):
    parameters = {}
    callbacks = {}
    monkeypatch.setattr(module.Node, '__init__', lambda self, *args: None)
    monkeypatch.setattr(module.Node, 'declare_parameter',
                        lambda self, name, value: parameters.setdefault(name, value))
    monkeypatch.setattr(module.Node, 'get_parameter',
                        lambda self, name: SimpleNamespace(value=parameters[name]))

    def subscribe(self, message_type, topic, callback, qos):
        # This is the signature binding that failed inside rclpy at startup.
        inspect.signature(callback).bind(object())
        if message_type is Image:
            callbacks[topic] = callback
        return Mock()

    monkeypatch.setattr(module.Node, 'create_subscription', subscribe)
    monkeypatch.setattr(module.Node, 'create_publisher', Mock())
    monkeypatch.setattr(module.Node, 'create_timer', Mock())
    for name in ('VehicleSegmenter', 'Buffer', 'TransformListener'):
        monkeypatch.setattr(module, name, Mock())

    node = module.VehicleInstanceNode()
    rgb, depth = Image(), Image()
    callbacks[parameters['rgb_topic']](rgb)
    callbacks[parameters['depth_topic']](depth)
    assert list(node.rgb) == [rgb]
    assert list(node.depth) == [depth]
