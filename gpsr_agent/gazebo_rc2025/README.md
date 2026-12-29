# RC2025 Gazebo previews

Run `./preview.sh` for the furnished apartment or `./preview.sh kitchen` for the smaller change. Each uses a separate Gazebo partition. Neither starts ROS or spawns the robot.

The original RC2025 layout remains the default. Both copies remove the stale world state and two oversized Simple Desk meshes, fix the training table, and place five existing YCB objects on the kitchen table and counter. The furnished variant adds bedroom, lounge and office furniture. It has 38 movable YCB instances and a test cube. Each of the 15 competition placement surfaces carries at least two objects. The sink stays at its captured pose with a 57 cm cabinet and dishwasher to one side and the cached OpenRobotics refrigerator to the other. The original walls and openings remain in place. Room assignments and placements are provisional. Navigation maps and poses have not been recalibrated.

The cabinet, dishwasher, sofa, lamps, coat rack and plant are static approximations built from primitives. The pantry and storage rack use bookshelf models. Doors and appliances are decorative. The world does not include a new bathroom.

## Assets and checks

The world files use this machine's absolute paths. Keep the Catkin Extras checkout under `~/tmp_ycb_download`, the local Fuel cache, `~/gz_models`, the existing rto_description installation and this folder in place. The sink comes from [OpenRobotics KitchenSink](https://fuel.gazebosim.org/1.0/OpenRobotics/models/KitchenSink) by Roselle Carmen. Other furniture uses the local [Catkin Extras models](https://github.com/takeshi-pumas/catkin_extras/tree/32e4554/src/tmc_wrs_gazebo_world/models).

Run from this directory using system Python and Gazebo Harmonic.

```bash
python3 build_world.py
for world in rc2025_kitchen.sdf rc2025_furnished.sdf; do
    gz sdf -k "$world" && python3 check_world.py "$world"
done
```

Rebuilding overwrites the two generated copies. Edit the generator to keep changes. The headless check verifies model loading and dynamic positions over 1,000 steps. It does not test GUI rendering, robot clearance or grasp execution.

## Save furniture moved in Gazebo

Reload the regenerated world before capturing again so an older session cannot overwrite the updated kitchen layout. From this directory, while the furnished world is running, use the same Gazebo partition as the simulator. For the Takeshi terminal session use

```bash
GZ_PARTITION=takeshi_rc2025_furnished python3 capture_layout.py --save
python3 build_world.py
gz sdf -k rc2025_furnished.sdf
```

Omit the partition assignment for a default-partition launch. Omit `--save` for a read-only comparison. The capture reads one pose snapshot and stores changes in `furnished_layout.json` as world coordinates in metres and roll, pitch and yaw in radians. Rebuild after each save. The kitchen-only variant keeps its original layout.

This records furniture transforms only. It ignores the robot, people, loose objects and walls. It does not record deletions, scaling or newly spawned models. The furnished generator moves supported objects with their furniture using their original relative poses. It does not reload the running world.
