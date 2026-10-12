# Body state of the Twip, published by twip_state_estimator on /body_states and consumed by the
# RL policy (twip_controller). One message per IMU sample, at the estimator's control_rate.
# Vectors are in the sim/policy body frame (chassis_link): X lateral (wheel axle), Y forward, Z up.

# stamp = the /imu sample this estimate was computed from; frame_id = chassis_link
std_msgs/Header header

# Kalman-filtered body velocity [m/s]: (0, v_y, v_z) from WheelImuVelocityKalmanFilter
geometry_msgs/Vector3 linear_velocity

# Bias-corrected gyro [rad/s]
geometry_msgs/Vector3 angular_velocity

# Proper acceleration [m/s^2] (reads ~ +9.8 on Z when upright and still)
geometry_msgs/Vector3 linear_acceleration

# Estimated world -> body orientation (used for the tilt / fall check)
geometry_msgs/Quaternion orientation
