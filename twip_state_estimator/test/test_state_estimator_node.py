"""In-process test of state_estimator_node's IMU-triggered ticks (needs ROS 2 + twip_msgs sourced)."""
import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("twip_msgs.msg")

from sensor_msgs.msg import Imu, JointState  # noqa: E402

from twip_state_estimator.state_estimator_node import StateEstimatorNode, nearest_by_stamp  # noqa: E402


@pytest.fixture
def node():
    rclpy.init()
    n = StateEstimatorNode()
    published = []
    n._body_state_pub.publish = published.append
    n._odom_pub.publish = lambda msg: None
    n._tf = None
    n.published = published
    yield n
    n.destroy_node()
    rclpy.try_shutdown()


def _stamp(m, t):
    m.header.stamp.sec, m.header.stamp.nanosec = int(t), int(round((t % 1) * 1e9))
    return m


def _imu(t):
    m = Imu()
    m.linear_acceleration.z = 9.81  # upright, identity orientation (the Quaternion default)
    return _stamp(m, t)


def _joint_states(t, vel=0.0):
    m = JointState()
    m.name = ["left_wheel_joint", "right_wheel_joint"]
    m.position, m.velocity = [0.0, 0.0], [vel, vel]
    return _stamp(m, t)


def _pub_stamps(node):
    return [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in node.published]


def test_nearest_by_stamp():
    samples = [(1.00, "a"), (1.01, "b"), (1.02, "c")]
    assert nearest_by_stamp(samples, 1.012, 0.005) == (1.01, "b")
    assert nearest_by_stamp(samples, 1.05, 0.015) is None
    assert nearest_by_stamp([], 1.0, 1.0) is None


def test_imu_trigger_publishes_once_per_control_tick_with_the_sample_stamp(node):
    assert node.get_parameter("trigger").value == "imu"
    assert node.get_parameter("control_rate").value == 50.0
    assert node.get_parameter("sensor_rate").value == 100.0

    stamps = [100.0 + k / 100.0 for k in range(200)]  # 2 s of 100 Hz samples
    for t in stamps:
        node._on_joint_states(_joint_states(t))  # same instant, as the sim publishes them
        node._on_imu(_imu(t))

    # Every other 100 Hz sample is a 50 Hz tick, published immediately with that sample's stamp.
    assert len(node.published) == len(stamps) // 2
    assert all(abs(p - s) < 1e-6 for p, s in zip(_pub_stamps(node), stamps[::2]))


def test_tick_uses_the_joint_state_stamped_with_the_imu_sample(node):
    # Wheel data arrives one sample *ahead* of the IMU, still on even samples, spinning on odd ones.
    # Ticks land on even samples, so the matching wheel sample says v = 0; the newest would say
    # rolling backward at 10 rad/s (-0.5 m/s).
    def vel(k):
        return 10.0 if k % 2 else 0.0

    node._on_joint_states(_joint_states(100.0, vel=vel(0)))
    for k in range(20):
        t = 100.0 + k / 100.0
        node._on_joint_states(_joint_states(t + 0.01, vel=vel(k + 1)))
        node._on_imu(_imu(t))
    assert node.published
    assert abs(node.published[-1].linear_velocity.x) < 0.05


def test_tick_skipped_without_a_joint_state_near_the_imu_stamp(node):
    for k in range(20):
        t = 100.0 + k / 100.0
        node._on_joint_states(_joint_states(t - 0.1))  # 100 ms older than the IMU sample
        node._on_imu(_imu(t))
    assert node.published == []
