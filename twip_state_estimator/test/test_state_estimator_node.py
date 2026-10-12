"""In-process test of state_estimator_node's IMU-triggered ticks (needs ROS 2 + twip_msgs sourced)."""
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("twip_msgs.msg")

from sensor_msgs.msg import Imu, JointState  # noqa: E402

from twip_state_estimator.state_estimator_node import StateEstimatorNode  # noqa: E402


@pytest.fixture
def node():
    rclpy.init()
    n = StateEstimatorNode()
    yield n
    n.destroy_node()
    rclpy.try_shutdown()


def _imu(t):
    m = Imu()
    m.header.stamp.sec, m.header.stamp.nanosec = int(t), int(round((t % 1) * 1e9))
    m.linear_acceleration.z = 9.81
    return m


def _joint_states():
    m = JointState()
    m.name = ["left_wheel_joint", "right_wheel_joint"]
    m.position, m.velocity = [0.0, 0.0], [0.0, 0.0]
    return m


def test_imu_trigger_publishes_once_per_control_tick_with_the_sample_stamp(node):
    assert node.get_parameter("trigger").value == "imu"
    assert node.get_parameter("control_rate").value == 30.0
    published = []
    node._body_state_pub.publish = published.append
    node._odom_pub.publish = lambda msg: None
    node._tf = None

    imu_rate, seconds = 60.0, 2.0
    stamps = [100.0 + k / imu_rate for k in range(int(seconds * imu_rate))]
    for t in stamps:
        node._on_joint_states(_joint_states())  # keep wheel data fresh (node clock = wall time)
        node._on_imu(_imu(t))

    # Every other 60 Hz sample is a 30 Hz tick, published immediately with that sample's stamp.
    pub_stamps = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in published]
    assert len(published) == len(stamps) // 2
    assert all(abs(p - s) < 1e-6 for p, s in zip(pub_stamps, stamps[::2]))
