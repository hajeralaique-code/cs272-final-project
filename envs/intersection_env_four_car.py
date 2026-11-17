# NumPy supports arrays, road geometry, and numerical conversions
import numpy as np

from highway_env.envs.intersection_env import IntersectionEnv
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.graphics import VehicleGraphics

from highway_env.road.road import Road, RoadNetwork
from highway_env.road.lane import (
    AbstractLane,
    StraightLane,
    CircularLane,
    LineType,
)

# COLORS
# Customizes the visualization so parked vehicles are shown in red,
# making the stationary obstruction vehicles easy to identify

# Save HighwayEnv's original renderer so normal vehicles keep their default colors
ORIGINAL_GET_COLOR = VehicleGraphics.get_color

def custom_get_color(vehicle, transparent=False):

    # Added parked vehicles are red
    if getattr(vehicle, "is_parked", False):

        if transparent:
            return (220, 40, 40, 30)

        return (220, 40, 40)

    return ORIGINAL_GET_COLOR(
        vehicle,
        transparent,
    )


VehicleGraphics.get_color = staticmethod(
    custom_get_color
)

# TRAFFIC VEHICLE WITH BEHAVIOR
# Extends HighwayEnv IDM with an independently sampled hidden traffic behavior
# Behavior sets desired speed while IDM handles safe same-lane following

class BehaviorTrafficVehicle(IDMVehicle):
    """
    Cross-traffic vehicle with an independently sampled semantic behavior

    The semantic behavior defines the vehicle's desired speed
    HighwayEnv IDM handles the actual acceleration and safe following
    """

    def __init__(
        self,
        road,
        position,
        heading,
        speed,
        behavior="constant",
    ):

        super().__init__(
            road=road,
            position=position,
            heading=heading,
            speed=speed,
        )

        self.behavior = behavior

        # Save the original desired speed for constant behavior
        self.constant_target_speed = float(speed)

        # Cross traffic stays in its assigned lane
        self.enable_lane_change = False

        # Set the desired speed associated with the sampled behavior
        self.target_speed = self._behavior_target_speed()

    def _behavior_target_speed(self):

        # Accelerating traffic tries to reach the cross-traffic speed limit
        if self.behavior == "accelerate":

            return 12.0

        # Decelerating traffic slows down but continues moving forward
        if self.behavior == "decelerate":

            return 1.0

        # Constant traffic tries to maintain its sampled initial speed
        return self.constant_target_speed

    def act(self, action=None):

        # Keep the semantic behavior mapped to the same desired speed
        self.target_speed = self._behavior_target_speed()

        # HighwayEnv IDM computes safe longitudinal acceleration using
        # the preceding vehicle and follows the assigned route
        super().act(action)

        # This environment has no lane-changing cross traffic
        self.target_lane_index = self.lane_index


class CrossTrafficRoad(Road):
    """
    Road used by the custom four-car intersection

    Cross traffic keeps right of way and does not use HighwayEnv's
    intersection-yield regulation

    HighwayEnv's connected-lane search is still used for same-stream
    front/rear following across consecutive lane segments

    Opposite-direction traffic is filtered out of IDM neighbor results
    so a west-to-east vehicle never follows an east-to-west vehicle

    Road.step() still performs normal vehicle motion and collision checks
    so an unsafe ego turn can still physically collide with cross traffic
    """

    def neighbour_vehicles(
        self,
        vehicle,
        lane_index=None,
    ):

        front_vehicle, rear_vehicle = (
            super().neighbour_vehicles(
                vehicle,
                lane_index,
            )
        )

        # Only apply stream filtering to the four custom traffic vehicles
        if not isinstance(
            vehicle,
            BehaviorTrafficVehicle,
        ):

            return (
                front_vehicle,
                rear_vehicle,
            )

        vehicle_stream = getattr(
            vehicle,
            "traffic_stream",
            None,
        )

        def same_stream(candidate):

            if candidate is None:

                return None

            if not isinstance(
                candidate,
                BehaviorTrafficVehicle,
            ):

                return None

            if getattr(
                candidate,
                "traffic_stream",
                None,
            ) != vehicle_stream:

                return None

            return candidate

        return (
            same_stream(
                front_vehicle
            ),
            same_stream(
                rear_vehicle
            ),
        )

# OCCLUDED T-INTERSECTION
# Defines the main T-intersection environment used by the project
# It combines traffic variation, occlusion, local sensing, and communication

class OccludedIntersectionEnv(IntersectionEnv):
    """
    Communication-efficient left-turn scenario

    Ego:
        starts stopped on the south approach
        must turn left onto the two-way road

    Traffic:
        two vehicles approach from the left
        two vehicles approach from the right

    Each side independently varies in:

        occlusion:
            partial / full

        speed:
            slow / fast

        behavior:
            constant / accelerate / decelerate

    The environment controls TRUE state and local visibility

    It does NOT decide:
        when to request
        which vehicle to request
        when to wait
        when to turn
    """

    # CONFIG
    # Defines the default simulator and experiment settings
    # Scenario properties can be fixed manually or randomized each episode

    @classmethod
    def default_config(cls):

        # Start from HighwayEnv defaults, then specialize them for this experiment
        config = super().default_config()

        config.update(
            {
                "initial_vehicle_count": 0,
                "spawn_probability": 0,
                "duration": 30,
                "controlled_vehicles": 1,
                "destination": "o1",
                "neighbour_vehicles_connected_lanes": True,

                "screen_width": 700,
                "screen_height": 600,
                "centering_position": [
                    0.5,
                    0.42,
                ],
                "scaling": 7.0,

                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 23,
                    "features": [
                        "presence",
                        "x",
                        "y",
                        "vx",
                        "vy",
                    ],
                    "absolute": True,
                    "flatten": False,
                },

                # EXPERIMENT PARAMETERS

                # None means sample randomly each episode
                #
                # Allowed:
                #   partial
                #   full

                "left_occlusion": None,
                "right_occlusion": None,

                # Allowed:
                #   slow
                #   fast

                "left_speed_class": None,
                "right_speed_class": None,
                "left_front_speed_class": None,
                "left_rear_speed_class": None,
                "right_front_speed_class": None,
                "right_rear_speed_class": None,

                # Allowed:
                #   constant
                #   accelerate
                #   decelerate

                "left_behavior": None,
                "right_behavior": None,
                "left_front_behavior": None,
                "left_rear_behavior": None,
                "right_front_behavior": None,
                "right_rear_behavior": None,
            }
        )

        return config

    # ROAD
    # Constructs the custom T-intersection as connected lane segments
    # It includes the ego approach/turn and both directions of cross traffic

    def _make_road(self):

        lane_width = (
            AbstractLane.DEFAULT_WIDTH
        )

        right_turn_radius = (
            lane_width + 5
        )

        left_turn_radius = (
            right_turn_radius
            + lane_width
        )

        outer_distance = (
            right_turn_radius
            + lane_width / 2
        )

        access_length = 100

        # The road is represented as a directed graph of connected lane segments
        net = RoadNetwork()

        none = LineType.NONE
        continuous = LineType.CONTINUOUS
        striped = LineType.STRIPED

        # SOUTH APPROACH - EGO
        # Creates the straight south approach where the ego starts before
        # entering the intersection and attempting its left turn

        net.add_lane(
            "o0",
            "ir0",
            StraightLane(
                [
                    lane_width / 2,
                    access_length
                    + outer_distance,
                ],
                [
                    lane_width / 2,
                    outer_distance,
                ],
                line_types=[
                    striped,
                    continuous,
                ],
                priority=1,
                speed_limit=10.0,
            ),
        )

        # EGO LEFT TURN
        # Creates the curved lane the ego follows when making its left turn
        # from the south approach onto the main east-west road

        left_center = np.array(
            [
                -left_turn_radius
                + lane_width / 2,

                left_turn_radius
                - lane_width / 2,
            ]
        )

        net.add_lane(
            "ir0",
            "il1",
            CircularLane(
                left_center,
                left_turn_radius,
                np.radians(0),
                np.radians(-90),
                clockwise=False,
                line_types=[
                    none,
                    none,
                ],
                priority=0,
                speed_limit=10.0,
            ),
        )

        # WEST -> EAST
        # Creates the connected lane segments used by traffic approaching
        # from the left and traveling west to east through the intersection

        net.add_lane(
            "o1",
            "ir1",
            StraightLane(
                [
                    -access_length
                    - outer_distance,
                    lane_width / 2,
                ],
                [
                    -outer_distance,
                    lane_width / 2,
                ],
                line_types=[
                    striped,
                    continuous,
                ],
                priority=3,
                speed_limit=12.0,
            ),
        )

        net.add_lane(
            "ir1",
            "il3",
            StraightLane(
                [
                    -outer_distance,
                    lane_width / 2,
                ],
                [
                    outer_distance,
                    lane_width / 2,
                ],
                line_types=[
                    striped,
                    none,
                ],
                priority=3,
                speed_limit=12.0,
            ),
        )

        net.add_lane(
            "il3",
            "o3",
            StraightLane(
                [
                    outer_distance,
                    lane_width / 2,
                ],
                [
                    access_length
                    + outer_distance,
                    lane_width / 2,
                ],
                line_types=[
                    none,
                    continuous,
                ],
                priority=3,
                speed_limit=12.0,
            ),
        )

        # EAST -> WEST
        # Creates the connected lane segments used by traffic approaching
        # from the right and traveling east to west through the intersection

        net.add_lane(
            "o3",
            "ir3",
            StraightLane(
                [
                    access_length
                    + outer_distance,
                    -lane_width / 2,
                ],
                [
                    outer_distance,
                    -lane_width / 2,
                ],
                line_types=[
                    striped,
                    continuous,
                ],
                priority=3,
                speed_limit=12.0,
            ),
        )

        net.add_lane(
            "ir3",
            "il1",
            StraightLane(
                [
                    outer_distance,
                    -lane_width / 2,
                ],
                [
                    -outer_distance,
                    -lane_width / 2,
                ],
                line_types=[
                    striped,
                    none,
                ],
                priority=3,
                speed_limit=12.0,
            ),
        )

        net.add_lane(
            "il1",
            "o1",
            StraightLane(
                [
                    -outer_distance,
                    -lane_width / 2,
                ],
                [
                    -access_length
                    - outer_distance,
                    -lane_width / 2,
                ],
                line_types=[
                    none,
                    continuous,
                ],
                priority=3,
                speed_limit=12.0,
            ),
        )

        self.road = CrossTrafficRoad(
            network=net,
            np_random=self.np_random,
            record_history=self.config[
                "show_trajectories"
            ],
            neighbour_vehicles_connected_lanes=
                self.config[
                    "neighbour_vehicles_connected_lanes"
                ],
        )

    # PARAMETER SAMPLING
    # Provides helper functions for generating different traffic scenarios
    # Occlusion, speed class, and behavior can be fixed or randomly sampled

    def _sample_occlusion(
        self,
        configured_value,
    ):

        if configured_value is not None:

            if configured_value not in (
                "partial",
                "full",
            ):

                raise ValueError(
                    "Occlusion must be "
                    "'partial' or 'full'."
                )

            return configured_value

        return str(
            self.np_random.choice(
                [
                    "partial",
                    "full",
                ]
            )
        )

    def _sample_speed_class(
        self,
        configured_value,
    ):

        if configured_value is not None:

            if configured_value not in (
                "slow",
                "fast",
            ):

                raise ValueError(
                    "Speed class must be "
                    "'slow' or 'fast'."
                )

            return configured_value

        return str(
            self.np_random.choice(
                [
                    "slow",
                    "fast",
                ]
            )
        )

    def _sample_behavior(
        self,
        configured_value,
    ):

        if configured_value is not None:

            if configured_value not in (
                "constant",
                "accelerate",
                "decelerate",
            ):

                raise ValueError(
                    "Behavior must be "
                    "'constant', "
                    "'accelerate', or "
                    "'decelerate'."
                )

            return configured_value

        return str(
            self.np_random.choice(
                [
                    "constant",
                    "accelerate",
                    "decelerate",
                ]
            )
        )

    def _initial_speed_from_class(
        self,
        speed_class,
    ):

        if speed_class == "slow":

            return float(
                self.np_random.uniform(
                    4.0,
                    6.5,
                )
            )

        return float(
            self.np_random.uniform(
                8.0,
                11.0,
            )
        )

    # RESET
    # Builds a fresh driving scenario at the beginning of each episode
    # It creates the road, ego, cross traffic, and parked obstacles

    def _reset(self):

        # CUSTOM ROAD
        # Rebuilds our custom T-intersection instead of HighwayEnv's normal
        # four-way intersection, which contains roads not used in this task
        #
        # We intentionally do NOT call: super()._reset() or: self._make_vehicles(...)
        #
        # because HighwayEnv's original IntersectionEnv is a
        # four-way intersection and can reference road "o2"
        #
        # This project uses a custom T-intersection

        self._make_road()

        # CREATE EGO DIRECTLY
        # Places the ego stopped on the south approach and assigns its route
        # The route requires the left turn that defines the driving task

        ego_lane = (
            self.road.network.get_lane(
                (
                    "o0",
                    "ir0",
                    0,
                )
            )
        )

        ego_longitudinal = 94.0

        ego = self.action_type.vehicle_class(
            road=self.road,
            position=ego_lane.position(
                ego_longitudinal,
                0,
            ),
            heading=ego_lane.heading_at(
                ego_longitudinal
            ),
            speed=0.0,
        )

        ego.route = [
            (
                "o0",
                "ir0",
                0,
            ),
            (
                "ir0",
                "il1",
                None,
            ),
            (
                "il1",
                "o1",
                None,
            ),
        ]

        self.controlled_vehicles = [
            ego
        ]

        self.road.vehicles = [
            ego
        ]

        # SAMPLE SCENARIO
        # Each side shares one physical occlusion condition while every traffic
        # vehicle independently samples its own speed class and hidden behavior

        self.left_occlusion = self._sample_occlusion(
            self.config["left_occlusion"]
        )
        self.right_occlusion = self._sample_occlusion(
            self.config["right_occlusion"]
        )

        def configured(primary, fallback):
            value = self.config.get(primary)
            if value is not None:
                return value
            return self.config.get(fallback)

        self.left_front_speed_class = self._sample_speed_class(
            configured("left_front_speed_class", "left_speed_class")
        )
        self.left_rear_speed_class = self._sample_speed_class(
            configured("left_rear_speed_class", "left_speed_class")
        )
        self.right_front_speed_class = self._sample_speed_class(
            configured("right_front_speed_class", "right_speed_class")
        )
        self.right_rear_speed_class = self._sample_speed_class(
            configured("right_rear_speed_class", "right_speed_class")
        )

        self.left_front_behavior = self._sample_behavior(
            configured("left_front_behavior", "left_behavior")
        )
        self.left_rear_behavior = self._sample_behavior(
            configured("left_rear_behavior", "left_behavior")
        )
        self.right_front_behavior = self._sample_behavior(
            configured("right_front_behavior", "right_behavior")
        )
        self.right_rear_behavior = self._sample_behavior(
            configured("right_rear_behavior", "right_behavior")
        )

        # RANDOM TRAFFIC START POSITIONS
        # Front vehicles begin closer to the intersection and rear vehicles
        # start behind them with a safe randomized gap

        left_front_start = float(self.np_random.uniform(70.0, 85.0))
        right_front_start = float(self.np_random.uniform(70.0, 85.0))

        left_gap = float(self.np_random.uniform(22.0, 32.0))
        right_gap = float(self.np_random.uniform(22.0, 32.0))

        left_rear_start = left_front_start - left_gap
        right_rear_start = right_front_start - right_gap

        left_lane = self.road.network.get_lane(("o1", "ir1", 0))
        right_lane = self.road.network.get_lane(("o3", "ir3", 0))

        left_route = [
            ("o1", "ir1", 0),
            ("ir1", "il3", None),
            ("il3", "o3", None),
        ]
        right_route = [
            ("o3", "ir3", 0),
            ("ir3", "il1", None),
            ("il1", "o1", None),
        ]

        def make_traffic(
            lane,
            longitudinal,
            speed_class,
            behavior,
            route,
            traffic_stream,
        ):
            vehicle = BehaviorTrafficVehicle(
                road=self.road,
                position=lane.position(longitudinal, 0),
                heading=lane.heading_at(longitudinal),
                speed=self._initial_speed_from_class(speed_class),
                behavior=behavior,
            )
            vehicle.route = list(route)
            vehicle.traffic_stream = traffic_stream
            return vehicle

        # LEFT FRONT / REAR
        self.left_front_traffic = make_traffic(
            left_lane,
            left_front_start,
            self.left_front_speed_class,
            self.left_front_behavior,
            left_route,
            "left",
        )
        self.left_rear_traffic = make_traffic(
            left_lane,
            left_rear_start,
            self.left_rear_speed_class,
            self.left_rear_behavior,
            left_route,
            "left",
        )

        # RIGHT FRONT / REAR
        self.right_front_traffic = make_traffic(
            right_lane,
            right_front_start,
            self.right_front_speed_class,
            self.right_front_behavior,
            right_route,
            "right",
        )
        self.right_rear_traffic = make_traffic(
            right_lane,
            right_rear_start,
            self.right_rear_speed_class,
            self.right_rear_behavior,
            right_route,
            "right",
        )

        # Backward-compatible aliases temporarily point to the front vehicles
        # Downstream learning code will be expanded next to represent all four
        self.left_traffic = self.left_front_traffic
        self.right_traffic = self.right_front_traffic
        self.left_behavior = self.left_front_behavior
        self.right_behavior = self.right_front_behavior
        self.left_speed_class = self.left_front_speed_class
        self.right_speed_class = self.right_front_speed_class

        self.road.vehicles.extend(
            [
                self.left_front_traffic,
                self.left_rear_traffic,
                self.right_front_traffic,
                self.right_rear_traffic,
            ]
        )

        # PARKED OBSTACLES
        # Adds the parked vehicles used to create the visual scene and the
        # designated obstacles associated with partial or full occlusion

        self._create_parked_obstacles()

    # PARKED VEHICLES
    # Contains helpers for creating stationary parked cars
    # Flags distinguish true occluding vehicles from background parked cars

    def _create_parked_vehicle(
        self,
        position,
        side,
        occlusion_type,
    ):

        parked_car = Vehicle(
            road=self.road,
            position=np.asarray(
                position,
                dtype=float,
            ),
            heading=0.0,
            speed=0.0,
        )

        parked_car.route = None

        parked_car.is_parked = True
        parked_car.is_occluding_vehicle = True

        parked_car.parked_side = (
            side
        )

        parked_car.occlusion_type = (
            occlusion_type
        )

        parked_car.obstacle_size = (
            "small"
            if occlusion_type
            == "partial"
            else "large"
        )

        self.road.vehicles.append(
            parked_car
        )

        return parked_car

    def _create_parked_obstacles(self):

        # BACKGROUND PARKED CARS
        # Places additional parked cars along the road to build the scene
        # These are background objects rather than the main occlusion source

        background_positions = [
            [-50.0, 7.0],
            [-40.0, 7.0],
            [-30.0, 7.0],
            [-20.0, 7.0],

            [20.0, 7.0],
            [30.0, 7.0],
            [40.0, 7.0],
            [50.0, 7.0],

            [-50.0, -7.0],
            [-40.0, -7.0],
            [-30.0, -7.0],
            [-20.0, -7.0],

            [20.0, -7.0],
            [30.0, -7.0],
            [40.0, -7.0],
            [50.0, -7.0],
        ]

        for position in background_positions:

            parked_car = Vehicle(
                road=self.road,
                position=np.asarray(
                    position,
                    dtype=float,
                ),
                heading=0.0,
                speed=0.0,
            )

            parked_car.route = None
            parked_car.is_parked = True
            parked_car.is_occluding_vehicle = False

            self.road.vehicles.append(
                parked_car
            )

        # LEFT OCCLUDING VEHICLE
        # Places the designated parked obstacle on the left side
        # Its metadata records the current left partial/full condition

        self.left_parked_obstacle = (
            self._create_parked_vehicle(
                position=[
                    -11.0,
                    7.0,
                ],
                side="left",
                occlusion_type=
                    self.left_occlusion,
            )
        )

        # RIGHT OCCLUDING VEHICLE
        # Places the designated parked obstacle on the right side
        # Its metadata records the current right partial/full condition

        self.right_parked_obstacle = (
            self._create_parked_vehicle(
                position=[
                    11.0,
                    -7.0,
                ],
                side="right",
                occlusion_type=
                    self.right_occlusion,
            )
        )

    # KEEP PARKED VEHICLES
    # Overrides normal cleanup so parked cars remain in the environment
    # Moving vehicles can still be cleared without deleting the obstacles

    def _clear_vehicles(self):

        parked_vehicles = [
            vehicle
            for vehicle
            in self.road.vehicles
            if getattr(
                vehicle,
                "is_parked",
                False,
            )
        ]

        self.road.vehicles = [
            vehicle
            for vehicle
            in self.road.vehicles
            if not getattr(
                vehicle,
                "is_parked",
                False,
            )
        ]

        super()._clear_vehicles()

        self.road.vehicles.extend(
            parked_vehicles
        )

    # OCCLUSION
    # Converts partial/full occlusion into numerical context values
    # These values describe sensing conditions without revealing hidden traffic

    def get_occlusion_level(
        self,
        side,
    ):
        """
        Numerical description available to the ego.

        partial = 0.5
        full    = 1.0

        This describes visibility conditions.
        It does NOT reveal hidden traffic.
        """

        if side == "left":

            occlusion_type = (
                self.left_occlusion
            )

        elif side == "right":

            occlusion_type = (
                self.right_occlusion
            )

        else:

            raise ValueError(
                "side must be "
                "'left' or 'right'"
            )

        if occlusion_type == "partial":

            return 0.5

        return 1.0

    def get_visibility_level(
        self,
        side,
    ):

        return (
            1.0
            - self.get_occlusion_level(
                side
            )
        )

    # LOCAL TRAFFIC VISIBILITY / SENSING
    # Defines when position and speed are available through local sensing
    # Partial traffic is visible; full traffic stays hidden until emergence

    def _visibility_boundary(
        self,
        side,
    ):
        """
        Boundary used only for FULL occlusion

        PARTIAL OCCLUSION:
            position + speed are locally observable throughout
            the decision scenario

            Behavior is still hidden

        FULL OCCLUSION:
            position + speed remain hidden until the vehicle
            emerges near the intersection

            Behavior is still hidden

        Communication is separate from this sensing rule
        """

        if side == "left":

            occlusion_type = (
                self.left_occlusion
            )

        elif side == "right":

            occlusion_type = (
                self.right_occlusion
            )

        else:

            raise ValueError(
                "side must be "
                "'left' or 'right'"
            )

        # Partial traffic does not use a distance visibility
        # boundary because its kinematic state is locally
        # observable
        if occlusion_type == "partial":

            return None

        # Full occlusion hides the vehicle until it emerges
        # close to the intersection
        return 11.0


    def is_traffic_visible(
        self,
        vehicle,
    ):
        """
        Decide whether one of the four traffic vehicles has locally observable
        position and speed

        Partial occlusion exposes kinematics for both vehicles on that side
        Full occlusion hides each vehicle until that specific vehicle emerges
        Behavior is never revealed by local sensing
        """

        left_vehicles = (
            self.left_front_traffic,
            self.left_rear_traffic,
        )
        right_vehicles = (
            self.right_front_traffic,
            self.right_rear_traffic,
        )

        if vehicle in left_vehicles:
            side = "left"
            occlusion_type = self.left_occlusion
        elif vehicle in right_vehicles:
            side = "right"
            occlusion_type = self.right_occlusion
        else:
            return False

        if occlusion_type == "partial":
            return True

        boundary = self._visibility_boundary(side)
        x = float(vehicle.position[0])
        return -boundary <= x <= boundary


    def get_visible_traffic(self):
        """
        Return traffic whose position and speed are currently
        available through local sensing.

        This never exposes behavior.
        """

        visible = []

        for vehicle in (
            self.left_front_traffic,
            self.left_rear_traffic,
            self.right_front_traffic,
            self.right_rear_traffic,
        ):

            if self.is_traffic_visible(
                vehicle
            ):

                visible.append(
                    vehicle
                )

        return visible

    # TRUE TRAFFIC STATE
    # Provides complete simulator ground truth for controlled uses such as
    # world-model labels, oracle evaluation, and truthful communication replies

    def get_true_traffic_state(
        self,
        target,
    ):
        """
        Return simulator ground truth for one specific connected vehicle

        Supported targets are left_front, left_rear, right_front, right_rear
        The old left/right names remain temporary aliases for the front vehicle
        """

        aliases = {
            "left": "left_front",
            "right": "right_front",
        }
        target = aliases.get(target, target)

        mapping = {
            "left_front": (
                self.left_front_traffic,
                self.left_front_behavior,
                self.left_occlusion,
            ),
            "left_rear": (
                self.left_rear_traffic,
                self.left_rear_behavior,
                self.left_occlusion,
            ),
            "right_front": (
                self.right_front_traffic,
                self.right_front_behavior,
                self.right_occlusion,
            ),
            "right_rear": (
                self.right_rear_traffic,
                self.right_rear_behavior,
                self.right_occlusion,
            ),
        }

        if target not in mapping:
            raise ValueError(
                "target must be left_front, left_rear, right_front, or right_rear"
            )

        vehicle, behavior, occlusion = mapping[target]

        return {
            "target": target,
            "position": float(vehicle.position[0]),
            "speed": float(vehicle.speed),
            "behavior": behavior,
            "visible": bool(self.is_traffic_visible(vehicle)),
            "occlusion": occlusion,
        }


    # COMMUNICATION RESPONSE
    # Generates the truthful reply to an explicit communication request
    # PPO chooses both which side to ask and which information type to request

    def get_communication_message(
        self,
        target,
        message_type,
    ):
        """
        Return the requested information from one specific connected vehicle

        The request policy chooses the target vehicle and message type
        The environment only returns the truthful requested information
        """

        aliases = {
            "left": "left_front",
            "right": "right_front",
        }
        target = aliases.get(target, target)

        valid_targets = (
            "left_front",
            "left_rear",
            "right_front",
            "right_rear",
        )
        if target not in valid_targets:
            raise ValueError(
                "target must be left_front, left_rear, right_front, or right_rear"
            )

        if message_type not in ("behavior", "state"):
            raise ValueError(
                "message_type must be 'behavior' or 'state'"
            )

        true_state = self.get_true_traffic_state(target)

        if message_type == "behavior":
            return {
                "target": target,
                "message_type": "behavior",
                "behavior": true_state["behavior"],
            }

        return {
            "target": target,
            "message_type": "full_state",
            "position": true_state["position"],
            "speed": true_state["speed"],
        }


    # COMMUNICATION MESSAGE SIZE / COST
    # Assigns relative communication usage to each message type
    # Behavior costs 0.5 units while state costs 1.0 unit

    def get_message_cost_multiplier(
        self,
        message_type,
    ):
        """
        Relative communication cost based on WHAT information
        was requested.

        BEHAVIOR:
            semantic behavior label
            0.5 message units

        STATE:
            position + speed
            1.0 message unit

        Cost is independent of occlusion.

        The total communication penalty is still handled by the
        request-policy environment as:

            communication_cost * message_units

        Therefore:
            more requests -> more total cost

        and:
            richer requests -> more cost per request
        """

        if message_type == "behavior":

            return 0.5

        if message_type == "state":

            return 1.0

        raise ValueError(
            "message_type must be "
            "'behavior' or 'state'"
        )

    
    # LOCAL EGO OBSERVATION
    # Builds the 15-D observation available from local sensing alone
    # Hidden kinematics remain zero and behavior is never included

    def observe_local(self):
        """
        Build the local sensing observation for all four traffic vehicles

        Layout:
            ego_speed
            left_occlusion
            left_front visible/x/speed
            left_rear visible/x/speed
            right_occlusion
            right_front visible/x/speed
            right_rear visible/x/speed

        Behavior is never included in local sensing
        """

        ego = self.controlled_vehicles[0]
        observation = np.zeros(15, dtype=np.float32)
        observation[0] = float(ego.speed)

        observation[1] = self.get_occlusion_level("left")

        left_front_visible = self.is_traffic_visible(self.left_front_traffic)
        if left_front_visible:
            observation[2] = 1.0
            observation[3] = float(self.left_front_traffic.position[0])
            observation[4] = float(self.left_front_traffic.speed)

        left_rear_visible = self.is_traffic_visible(self.left_rear_traffic)
        if left_rear_visible:
            observation[5] = 1.0
            observation[6] = float(self.left_rear_traffic.position[0])
            observation[7] = float(self.left_rear_traffic.speed)

        observation[8] = self.get_occlusion_level("right")

        right_front_visible = self.is_traffic_visible(self.right_front_traffic)
        if right_front_visible:
            observation[9] = 1.0
            observation[10] = float(self.right_front_traffic.position[0])
            observation[11] = float(self.right_front_traffic.speed)

        right_rear_visible = self.is_traffic_visible(self.right_rear_traffic)
        if right_rear_visible:
            observation[12] = 1.0
            observation[13] = float(self.right_rear_traffic.position[0])
            observation[14] = float(self.right_rear_traffic.speed)

        return observation


    # SCENARIO DESCRIPTION
    # Returns readable metadata describing the randomized scenario
    # It is intended for debugging/evaluation rather than policy input

    def get_scenario_description(self):

        return {
            "left": {
                "occlusion": self.left_occlusion,
                "visibility_level": self.get_visibility_level("left"),
                "front": {
                    "speed_class": self.left_front_speed_class,
                    "behavior": self.left_front_behavior,
                    "state": self.get_true_traffic_state("left_front"),
                },
                "rear": {
                    "speed_class": self.left_rear_speed_class,
                    "behavior": self.left_rear_behavior,
                    "state": self.get_true_traffic_state("left_rear"),
                },
            },
            "right": {
                "occlusion": self.right_occlusion,
                "visibility_level": self.get_visibility_level("right"),
                "front": {
                    "speed_class": self.right_front_speed_class,
                    "behavior": self.right_front_behavior,
                    "state": self.get_true_traffic_state("right_front"),
                },
                "rear": {
                    "speed_class": self.right_rear_speed_class,
                    "behavior": self.right_rear_behavior,
                    "state": self.get_true_traffic_state("right_rear"),
                },
            },
        }

