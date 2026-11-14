import numpy as np

from highway_env.envs.intersection_env import IntersectionEnv
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.graphics import VehicleGraphics

from highway_env.road.road import RoadNetwork
from highway_env.road.lane import (
    AbstractLane,
    StraightLane,
    CircularLane,
    LineType,
)
from highway_env.road.regulation import RegulatedRoad


# ============================================================
# COLORS
# ============================================================

ORIGINAL_GET_COLOR = VehicleGraphics.get_color


def custom_get_color(vehicle, transparent=False):

    # Parked vehicles are red.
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


# ============================================================
# TRAFFIC VEHICLE WITH BEHAVIOR
# ============================================================

class BehaviorTrafficVehicle(Vehicle):
    """
    Approaching traffic can have one of three behaviors:

        constant
        accelerate
        decelerate

    This is TRUE environment state.

    The ego does not automatically receive this information.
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

        if behavior == "accelerate":
            self.behavior_acceleration = 0.6

        elif behavior == "decelerate":
            self.behavior_acceleration = -0.6

        else:
            self.behavior_acceleration = 0.0

    def step(self, dt):

        if self.behavior == "accelerate":

            self.speed = min(
                self.speed
                + self.behavior_acceleration * dt,
                12.0,
            )

        elif self.behavior == "decelerate":

            self.speed = max(
                self.speed
                + self.behavior_acceleration * dt,
                1.0,
            )

        super().step(dt)


class EfficientRegulatedRoad(RegulatedRoad):
    """
    RegulatedRoad optimized for this project.

    HighwayEnv's normal RegulatedRoad checks every vehicle
    against every other vehicle for possible trajectory
    conflicts.

    Our environment contains many stationary parked vehicles
    whose purpose is only to create visual occlusion.

    They do not need intersection right-of-way prediction.

    This class temporarily removes parked vehicles from the
    expensive regulation calculation, while keeping them in
    road.vehicles for:
        rendering
        occlusion
        collision geometry
        local sensing

    The actual moving vehicles still use HighwayEnv's normal
    regulation:
        ego
        left traffic
        right traffic
    """

    def enforce_road_rules(self):

        all_vehicles = self.vehicles

        moving_vehicles = [
            vehicle
            for vehicle in all_vehicles
            if not getattr(
                vehicle,
                "is_parked",
                False,
            )
        ]

        try:

            self.vehicles = moving_vehicles

            super().enforce_road_rules()

        finally:

            self.vehicles = all_vehicles

# ============================================================
# OCCLUDED T-INTERSECTION
# ============================================================

class OccludedIntersectionEnv(IntersectionEnv):
    """
    Communication-efficient left-turn scenario.

    Ego:
        starts stopped on the south approach
        must turn left onto the two-way road

    Traffic:
        one vehicle approaches from the left
        one vehicle approaches from the right

    Each side independently varies in:

        occlusion:
            partial / full

        speed:
            slow / fast

        behavior:
            constant / accelerate / decelerate

    The environment controls TRUE state and local visibility.

    It does NOT decide:
        when to request
        which vehicle to request
        when to wait
        when to turn
    """

    # ========================================================
    # CONFIG
    # ========================================================

    @classmethod
    def default_config(cls):

        config = super().default_config()

        config.update(
            {
                "initial_vehicle_count": 0,
                "spawn_probability": 0,
                "duration": 30,
                "controlled_vehicles": 1,
                "destination": "o1",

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

                # ============================================
                # EXPERIMENT PARAMETERS
                # ============================================

                # None means sample randomly each episode.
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

                # Allowed:
                #   constant
                #   accelerate
                #   decelerate

                "left_behavior": None,
                "right_behavior": None,
            }
        )

        return config

    # ========================================================
    # ROAD
    # ========================================================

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

        net = RoadNetwork()

        none = LineType.NONE
        continuous = LineType.CONTINUOUS
        striped = LineType.STRIPED

        # ====================================================
        # SOUTH APPROACH - EGO
        # ====================================================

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

        # ====================================================
        # EGO LEFT TURN
        # ====================================================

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

        # ====================================================
        # WEST -> EAST
        # ====================================================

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

        # ====================================================
        # EAST -> WEST
        # ====================================================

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

        self.road = EfficientRegulatedRoad(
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

    # ========================================================
    # PARAMETER SAMPLING
    # ========================================================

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

    # ========================================================
    # RESET
    # ========================================================

    def _reset(self):

        # ====================================================
        # CUSTOM ROAD
        # ====================================================
        #
        # We intentionally do NOT call:
        #
        #     super()._reset()
        #
        # or:
        #
        #     self._make_vehicles(...)
        #
        # because HighwayEnv's original IntersectionEnv is a
        # four-way intersection and can reference road "o2".
        #
        # This project uses a custom T-intersection.
        # ====================================================

        self._make_road()

        # ====================================================
        # CREATE EGO DIRECTLY
        # ====================================================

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

        # ====================================================
        # SAMPLE SCENARIO
        # ====================================================

        self.left_occlusion = (
            self._sample_occlusion(
                self.config[
                    "left_occlusion"
                ]
            )
        )

        self.right_occlusion = (
            self._sample_occlusion(
                self.config[
                    "right_occlusion"
                ]
            )
        )

        self.left_speed_class = (
            self._sample_speed_class(
                self.config[
                    "left_speed_class"
                ]
            )
        )

        self.right_speed_class = (
            self._sample_speed_class(
                self.config[
                    "right_speed_class"
                ]
            )
        )

        self.left_behavior = (
            self._sample_behavior(
                self.config[
                    "left_behavior"
                ]
            )
        )

        self.right_behavior = (
            self._sample_behavior(
                self.config[
                    "right_behavior"
                ]
            )
        )

        # ====================================================
        # RANDOM TRAFFIC START POSITIONS
        # ====================================================

        left_start = float(
            self.np_random.uniform(
                55.0,
                85.0,
            )
        )

        right_start = float(
            self.np_random.uniform(
                55.0,
                85.0,
            )
        )

        # ====================================================
        # LEFT -> RIGHT TRAFFIC
        # ====================================================

        left_lane = (
            self.road.network.get_lane(
                (
                    "o1",
                    "ir1",
                    0,
                )
            )
        )

        left_speed = (
            self._initial_speed_from_class(
                self.left_speed_class
            )
        )

        left_car = BehaviorTrafficVehicle(
            road=self.road,
            position=left_lane.position(
                left_start,
                0,
            ),
            heading=left_lane.heading_at(
                left_start
            ),
            speed=left_speed,
            behavior=self.left_behavior,
        )

        left_car.route = [
            (
                "o1",
                "ir1",
                0,
            ),
            (
                "ir1",
                "il3",
                None,
            ),
            (
                "il3",
                "o3",
                None,
            ),
        ]

        # ====================================================
        # RIGHT -> LEFT TRAFFIC
        # ====================================================

        right_lane = (
            self.road.network.get_lane(
                (
                    "o3",
                    "ir3",
                    0,
                )
            )
        )

        right_speed = (
            self._initial_speed_from_class(
                self.right_speed_class
            )
        )

        right_car = BehaviorTrafficVehicle(
            road=self.road,
            position=right_lane.position(
                right_start,
                0,
            ),
            heading=right_lane.heading_at(
                right_start
            ),
            speed=right_speed,
            behavior=self.right_behavior,
        )

        right_car.route = [
            (
                "o3",
                "ir3",
                0,
            ),
            (
                "ir3",
                "il1",
                None,
            ),
            (
                "il1",
                "o1",
                None,
            ),
        ]

        self.left_traffic = (
            left_car
        )

        self.right_traffic = (
            right_car
        )

        self.road.vehicles.append(
            left_car
        )

        self.road.vehicles.append(
            right_car
        )

        # ====================================================
        # PARKED OBSTACLES
        # ====================================================

        self._create_parked_obstacles()

    # ========================================================
    # PARKED VEHICLES
    # ========================================================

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

        # ====================================================
        # BACKGROUND PARKED CARS
        # ====================================================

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

        # ====================================================
        # LEFT OCCLUDING VEHICLE
        # ====================================================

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

        # ====================================================
        # RIGHT OCCLUDING VEHICLE
        # ====================================================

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

    # ========================================================
    # KEEP PARKED VEHICLES
    # ========================================================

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

    # ========================================================
    # OCCLUSION
    # ========================================================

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

    # ========================================================
    # LOCAL TRAFFIC VISIBILITY / SENSING
    # ========================================================

    def _visibility_boundary(
        self,
        side,
    ):
        """
        Boundary used only for FULL occlusion.

        PARTIAL OCCLUSION:
            position + speed are locally observable throughout
            the decision scenario.

            Behavior is still hidden.

        FULL OCCLUSION:
            position + speed remain hidden until the vehicle
            emerges near the intersection.

            Behavior is still hidden.

        Communication is separate from this sensing rule.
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
        # observable.
        if occlusion_type == "partial":

            return None

        # Full occlusion hides the vehicle until it emerges
        # close to the intersection.
        return 11.0


    def is_traffic_visible(
        self,
        vehicle,
    ):
        """
        Determine whether position + speed are available through
        local sensing.

        PARTIAL:
            position + speed are available locally.

        FULL:
            position + speed are hidden until the vehicle enters
            the emergence region near the intersection.

        Behavior is NEVER revealed by this function.
        """

        if vehicle is self.left_traffic:

            side = "left"

            occlusion_type = (
                self.left_occlusion
            )

        elif vehicle is self.right_traffic:

            side = "right"

            occlusion_type = (
                self.right_occlusion
            )

        else:

            return False

        # ----------------------------------------------------
        # PARTIAL OCCLUSION
        #
        # Ego has enough local sensing to observe the vehicle's
        # kinematic state:
        #
        #     position
        #     speed
        #
        # Behavior remains unknown unless communicated.
        # ----------------------------------------------------

        if occlusion_type == "partial":

            return True

        # ----------------------------------------------------
        # FULL OCCLUSION
        #
        # The vehicle remains hidden until it emerges close to
        # the intersection.
        # ----------------------------------------------------

        boundary = (
            self._visibility_boundary(
                side
            )
        )

        x = float(
            vehicle.position[0]
        )

        return (
            -boundary
            <= x
            <= boundary
        )


    def get_visible_traffic(self):
        """
        Return traffic whose position and speed are currently
        available through local sensing.

        This never exposes behavior.
        """

        visible = []

        for vehicle in (
            self.left_traffic,
            self.right_traffic,
        ):

            if self.is_traffic_visible(
                vehicle
            ):

                visible.append(
                    vehicle
                )

        return visible

    # ========================================================
    # TRUE TRAFFIC STATE
    # ========================================================

    def get_true_traffic_state(
        self,
        side,
    ):
        """
        Simulator ground truth.

        This may be used for:
            world-model training labels
            oracle evaluation
            truthful communication replies

        It must NOT automatically enter the ego's local
        observation when traffic is hidden.
        """

        if side == "left":

            vehicle = (
                self.left_traffic
            )

            behavior = (
                self.left_behavior
            )

            occlusion = (
                self.left_occlusion
            )

        elif side == "right":

            vehicle = (
                self.right_traffic
            )

            behavior = (
                self.right_behavior
            )

            occlusion = (
                self.right_occlusion
            )

        else:

            raise ValueError(
                "side must be "
                "'left' or 'right'"
            )

        return {
            "position":
                float(
                    vehicle.position[0]
                ),

            "speed":
                float(
                    vehicle.speed
                ),

            "behavior":
                behavior,

            "visible":
                bool(
                    self.is_traffic_visible(
                        vehicle
                    )
                ),

            "occlusion":
                occlusion,
        }

    # ========================================================
    # COMMUNICATION RESPONSE
    # ========================================================

    def get_communication_message(
        self,
        side,
        message_type,
    ):
        """
        Return truthful information requested from a connected
        vehicle.

        IMPORTANT:
        The request policy chooses BOTH:

            1. which side to request:
                   left / right

            2. what information to request:
                   behavior / state

        Occlusion does NOT determine the message type.

        BEHAVIOR MESSAGE:
            Returns only the semantic traffic behavior:
                constant
                accelerate
                decelerate

            This is the cheaper message.

        STATE MESSAGE:
            Returns the current kinematic state:
                position
                speed

            This is the more expensive message.

        The environment only provides the truthful answer.
        It does NOT decide whether the ego should communicate.
        """

        # ----------------------------------------------------
        # Validate side
        # ----------------------------------------------------

        if side not in (
            "left",
            "right",
        ):
            raise ValueError(
                "side must be "
                "'left' or 'right'"
            )

        # ----------------------------------------------------
        # Validate requested information type
        # ----------------------------------------------------

        if message_type not in (
            "behavior",
            "state",
        ):
            raise ValueError(
                "message_type must be "
                "'behavior' or 'state'"
            )

        # ----------------------------------------------------
        # Obtain simulator ground truth.
        #
        # This does NOT automatically enter the ego belief.
        # It is used only to construct the truthful reply that
        # the ego explicitly requested.
        # ----------------------------------------------------

        true_state = (
            self.get_true_traffic_state(
                side
            )
        )

        # ----------------------------------------------------
        # CHEAP SEMANTIC MESSAGE
        # ----------------------------------------------------

        if message_type == "behavior":

            return {
                "message_type":
                    "behavior",

                "behavior":
                    true_state[
                        "behavior"
                    ],
            }

        # ----------------------------------------------------
        # RICHER KINEMATIC STATE MESSAGE
        # ----------------------------------------------------
        #
        # Keep the returned name "full_state" for compatibility
        # with the existing belief-update code.
        # ----------------------------------------------------

        return {
            "message_type":
                "full_state",

            "position":
                true_state[
                    "position"
                ],

            "speed":
                true_state[
                    "speed"
                ],
        }


    # ========================================================
    # COMMUNICATION MESSAGE SIZE / COST
    # ========================================================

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

    
    # ========================================================
    # LOCAL EGO OBSERVATION
    # ========================================================

    def observe_local(self):
        """
        [
            ego_speed,

            left_occlusion,
            left_visible,
            left_x_if_visible,
            left_speed_if_visible,

            right_occlusion,
            right_visible,
            right_x_if_visible,
            right_speed_if_visible,
        ]

        Hidden x/speed values remain zero.

        Communication messages are handled separately.
        """

        ego = (
            self.controlled_vehicles[0]
        )

        observation = np.zeros(
            9,
            dtype=np.float32,
        )

        # ====================================================
        # EGO
        # ====================================================

        observation[0] = float(
            ego.speed
        )

        # ====================================================
        # LEFT
        # ====================================================

        observation[1] = (
            self.get_occlusion_level(
                "left"
            )
        )

        left_visible = (
            self.is_traffic_visible(
                self.left_traffic
            )
        )

        if left_visible:

            observation[2] = 1.0

            observation[3] = float(
                self.left_traffic.position[0]
            )

            observation[4] = float(
                self.left_traffic.speed
            )

        # ====================================================
        # RIGHT
        # ====================================================

        observation[5] = (
            self.get_occlusion_level(
                "right"
            )
        )

        right_visible = (
            self.is_traffic_visible(
                self.right_traffic
            )
        )

        if right_visible:

            observation[6] = 1.0

            observation[7] = float(
                self.right_traffic.position[0]
            )

            observation[8] = float(
                self.right_traffic.speed
            )

        return observation

    # ========================================================
    # SCENARIO DESCRIPTION
    # ========================================================

    def get_scenario_description(self):

        return {
            "left": {
                "occlusion":
                    self.left_occlusion,

                "visibility_level":
                    self.get_visibility_level(
                        "left"
                    ),

                "speed_class":
                    self.left_speed_class,

                "behavior":
                    self.left_behavior,
            },

            "right": {
                "occlusion":
                    self.right_occlusion,

                "visibility_level":
                    self.get_visibility_level(
                        "right"
                    ),

                "speed_class":
                    self.right_speed_class,

                "behavior":
                    self.right_behavior,
            },
        }