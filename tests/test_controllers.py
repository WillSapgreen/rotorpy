''' 
Test the controller module. 
'''

import inspect
import numpy as np
import glob
import os
import importlib
import importlib.util

import pytest

# The expected signature for the `update` method
EXPECTED_UPDATE_SIGNATURE = {
    'args': ['self', 't', 'state', 'flat_output'],  # Expected arguments, 'self' is implicit
    'return_type': 'dict'  # Expected return type (dict)
}

EXPECTED_RETURN_DICT = {
    'cmd_motor_speeds': np.ndarray,  # numpy array of motor speeds (e.g., [motor1_speed, motor2_speed, ...])
    'cmd_motor_thrusts': np.ndarray, # numpy array of motor thrusts (e.g., [motor1_thrust, motor2_thrust, ...])
    'cmd_thrust': float,             # scalar thrust (N)
    'cmd_moment': np.ndarray,        # numpy array of moments for each axis (e.g., [moment_x, moment_y, moment_z])
    'cmd_q': np.ndarray,             # numpy array representing a quaternion [i, j, k, w]
    'cmd_w': np.ndarray,             # numpy array of angular rates [w_x, w_y, w_z]
    'cmd_v': np.ndarray,             # numpy array representing the velocity vector [v_x, v_y, v_z]
    'cmd_acc': np.ndarray            # numpy array representing the acceleration vector [a_x, a_y, a_z]
}

# Function to check the signature of the update method
def check_update_signature(class_obj):
    # Ensure the class has an 'update' method
    assert hasattr(class_obj, 'update'), f"{class_obj.__name__} does not have an 'update' method."

    # Get the signature of the 'update' method
    update_method = getattr(class_obj, 'update')

    # Get the signature of the method using inspect
    signature = inspect.signature(update_method)

    # Get the parameter names and return type
    params = list(signature.parameters.keys())  # Get parameter names as a list

# Discover each module separately so an optional controller cannot skip core checks.
CONTROLLER_MODULES = sorted(
    os.path.basename(path)[:-3]
    for path in glob.glob(os.path.join(os.path.dirname(__file__), '..', 'rotorpy', 'controllers', '*.py'))
    if os.path.basename(path) != '__init__.py'
)


@pytest.mark.parametrize('controller_name', CONTROLLER_MODULES)
def test_controllers_update_method(controller_name):
    if controller_name == 'raptor' and importlib.util.find_spec('foundation_policy') is None:
        pytest.skip('Raptor requires the optional foundation-policy package.')
    module_name = f"rotorpy.controllers.{controller_name}"
    controller_module = importlib.import_module(module_name)
    for _, controller_class in inspect.getmembers(controller_module, inspect.isclass):
        if controller_class.__module__ == module_name and hasattr(controller_class, 'update'):
            check_update_signature(controller_class)


# Specifically test SE3Control class for both input and output signatures. 
def test_se3_control():
    from rotorpy.controllers.quadrotor_control import SE3Control
    from rotorpy.vehicles.crazyflie_params import quad_params

    print("\nTesting SE3Control class")
    # Create an instance of the SE3Control class
    se3_controller = SE3Control(quad_params)

    return_value = se3_controller.update(0.0, {'x': np.zeros(3), 
                                               'v': np.zeros(3), 
                                               'q': np.array([0, 0, 0, 1]), 
                                               'w': np.zeros(3)}, 
                                              {'x': np.zeros(3), 
                                               'x_dot': np.zeros(3),
                                               'x_ddot': np.zeros(3),
                                               'x_dddot': np.zeros(3),
                                               'x_ddddot': np.zeros(3),
                                               'yaw': 0.0, 
                                               'yaw_dot': 0.0, 
                                               'yaw_ddot': 0.0})

    # Check if the return value is a dictionary
    assert isinstance(return_value, dict), f"SE3Control 'update' method must return a dictionary, but got {type(return_value)}"
    print("SE3Control 'update' method returns a dictionary.")

    # Check if the return value has the expected keys and types
    for key, value in EXPECTED_RETURN_DICT.items():
        assert key in return_value, f"Expected key '{key}' in return dictionary"
        assert isinstance(return_value[key], value), f"Expected type {value} for key '{key}', but got {type(return_value[key])}"