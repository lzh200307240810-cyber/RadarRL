if(SIM_BUILD_PYTHON)
    function(add_python_suite name file)
        add_test(NAME python.${name} COMMAND "${CMAKE_COMMAND}" -E env
            "PYTHONPATH=$<TARGET_FILE_DIR:sim_engine>" "SIM_DEMO=$<TARGET_FILE:sim_demo>"
            "${Python_EXECUTABLE}" -m unittest discover
            -s "${CMAKE_CURRENT_SOURCE_DIR}/tests" -p "${file}" -v)
        set_tests_properties(python.${name} PROPERTIES
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python" TIMEOUT 30)
    endfunction()

    add_python_suite(m3 test_simulation_env.py)
    add_python_suite(observations test_observations.py)
    add_python_suite(belief test_belief.py)
    add_python_suite(belief_manager test_belief_manager.py)
    add_python_suite(iq test_iq.py)
    add_python_suite(devices test_devices.py)
    add_python_suite(pulse_doppler test_pulse_doppler.py)
    add_python_suite(array_station test_array_station.py)
endif()

function(add_sim_tests suite target timeout)
    add_executable(${target} tests/test_${suite}.cpp)
    target_link_libraries(${target} PRIVATE sim_core)
    foreach(case IN LISTS ARGN)
        add_test(NAME ${suite}.${case} COMMAND ${target} ${case})
        set_tests_properties(${suite}.${case} PROPERTIES TIMEOUT ${timeout})
    endforeach()
endfunction()

add_sim_tests(baseband baseband_tests 10 transmitter antenna receiver composition)
add_sim_tests(devices device_tests 10 lifecycle validation scheduling runner)

add_sim_tests(radar radar_tests 30
    geometry pose cadence observations lifecycle validation runner
    stochastic_limits statistics repeatability mixed_returns pulse_doppler)
target_compile_definitions(radar_tests PRIVATE
    RADAR_SCENE="${CMAKE_CURRENT_SOURCE_DIR}/scenes/radar_geometry.json"
    STOCHASTIC_SCENE="${CMAKE_CURRENT_SOURCE_DIR}/scenes/radar_stochastic.json")

add_sim_tests(events event_tests 10
    multirate mutation reset validation runner worker_failure)
add_sim_tests(recording recording_tests 15
    samples episodes shutdown failure replay scheduled radar iq pulse_doppler devices array_station divergence)
target_compile_definitions(recording_tests PRIVATE
    ARRAY_STATION_SCENE="${CMAKE_CURRENT_SOURCE_DIR}/scenes/array_station.json")
target_link_libraries(recording_tests PRIVATE ${SIM_SQLITE})

add_sim_tests(scene scene_tests 30 defaults platform attitude validation)
add_test(NAME scene.batch COMMAND sim_demo --scene
    "${CMAKE_CURRENT_SOURCE_DIR}/scenes/motion_test.json" --batch)
set_tests_properties(scene.batch PROPERTIES PASS_REGULAR_EXPRESSION "tick=1000 time=20 s")

add_executable(entity_manager_tests tests/test_entity_manager.cpp)
target_link_libraries(entity_manager_tests PRIVATE sim_core)
add_test(NAME entities.management COMMAND entity_manager_tests)

add_sim_tests(world world_tests 30 motion reset snapshot validation entities)
add_sim_tests(runner runner_tests 20
    deadlines controls snapshots entities lifecycle realtime double_speed)
