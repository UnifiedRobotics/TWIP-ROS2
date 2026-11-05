# Body velocity of the Twip, published by twip_state_estimator on /body_states and consumed by the
# RL policy (twip_controller). One message per control tick, at the estimator's control_rate.
# Gyro, acceleration and orientation are not repeated here: the policy takes them from the /imu
# sample whose stamp this message carries.

# stamp = the /imu sample this estimate was computed from; frame_id = base_link
std_msgs/Header header

# Kalman-filtered body velocity [m/s] in the body frame (base_link, ROS REP 103: X forward,
# Y left (wheel axle), Z up): (v_x, 0, v_z) from WheelImuVelocityKalmanFilter
geometry_msgs/Vector3 linear_velocity
