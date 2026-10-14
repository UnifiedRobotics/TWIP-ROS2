from setuptools import find_packages, setup

package_name = 'twip_state_estimator'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='legion5',
    maintainer_email='ksementilli@hotmail.ca',
    description='TM151 IMU driver and Kalman-filter state estimator for the Twip robot.',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'tm151_node = twip_state_estimator.tm151_node:main',
            'state_estimator = twip_state_estimator.state_estimator_node:main',
            'velocity_plot = twip_state_estimator.velocity_plot_node:main',
        ],
    },
)
