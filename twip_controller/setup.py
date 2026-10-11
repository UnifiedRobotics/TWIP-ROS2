from glob import glob

from setuptools import find_packages, setup

package_name = 'twip_controller'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Policy checkpoints; the node resolves its `checkpoint` parameter relative to this dir.
        ('share/' + package_name + '/policy', glob('policy/*.pt')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='legion5',
    maintainer_email='ksementilli@hotmail.ca',
    description='RL policy inference for the Twip robot: /body_state + /joint_states + /cmd_vel -> /joint_commands.',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'twip_policy = twip_controller.policy_node:main',
        ],
    },
)
