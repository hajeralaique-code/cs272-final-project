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

ORIGINAL_GET_COLOR = VehicleGraphics.get_color


def custom_get_color(vehicle, transparent=False):
    # Parked vehicles are red
    if getattr(vehicle, "is_parked", False):
        if transparent:
            return (220, 40, 40, 30)

        return (220, 40, 40)

    # Normal HighwayEnv colors for ego and moving traffic
    return ORIGINAL_GET_COLOR(
        vehicle,
        transparent,
    )


VehicleGraphics.get_color = staticmethod(
    custom_get_color
)

class OccludedIntersectionEnv(IntersectionEnv):
    """
    No-communication baseline.

    - T-intersection
    - Ego starts stopped and makes a left turn
    - Two constant-speed vehicles approach from opposite directions
    - Parked vehicles create full occlusion
    - Ego only observes traffic after it emerges from occlusion
    - No communication
    """

    @classmethod
    def default_config(cls):
        config = super().default_config()

        config.update(
            {
                "initial_vehicle_count": 0,
                "spawn_probability": 0,
                "duration": 20,
                "controlled_vehicles": 1,
                "destination": "o1",

                "screen_width": 700,
                "screen_height": 600,
                "centering_position": [0.5, 0.42],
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
            }
        )

        return config

    # =========================================================
    # T-INTERSECTION ROAD
    # =========================================================

    def _make_road(self):
        lane_width = AbstractLane.DEFAULT_WIDTH

        right_turn_radius = lane_width + 5
        left_turn_radius = right_turn_radius + lane_width

        outer_distance = (
            right_turn_radius + lane_width / 2
        )

        access_length = 100

        net = RoadNetwork()

        none = LineType.NONE
        continuous = LineType.CONTINUOUS
        striped = LineType.STRIPED

        # =====================================================
        # SOUTH APPROACH - EGO
        # =====================================================

        net.add_lane(
            "o0",
            "ir0",
            StraightLane(
                [
                    lane_width / 2,
                    access_length + outer_distance,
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

        # Ego left turn: south -> west
        left_center = np.array(
            [
                -left_turn_radius + lane_width / 2,
                left_turn_radius - lane_width / 2,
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

        # =====================================================
        # WEST -> EAST
        # =====================================================

        net.add_lane(
            "o1",
            "ir1",
            StraightLane(
                [
                    -access_length - outer_distance,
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
                speed_limit=10.0,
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
                speed_limit=10.0,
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
                    access_length + outer_distance,
                    lane_width / 2,
                ],
                line_types=[
                    none,
                    continuous,
                ],
                priority=3,
                speed_limit=10.0,
            ),
        )

        # =====================================================
        # EAST -> WEST
        # =====================================================

        net.add_lane(
            "o3",
            "ir3",
            StraightLane(
                [
                    access_length + outer_distance,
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
                speed_limit=10.0,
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
                speed_limit=10.0,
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
                    -access_length - outer_distance,
                    -lane_width / 2,
                ],
                line_types=[
                    none,
                    continuous,
                ],
                priority=3,
                speed_limit=10.0,
            ),
        )

        self.road = RegulatedRoad(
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

    # =========================================================
    # RESET
    # =========================================================

    def _reset(self):
        super()._reset()

        # Keep only ego.
        ego = self.controlled_vehicles[0]
        self.road.vehicles = [ego]

        # =====================================================
        # EGO
        # =====================================================

        ego_lane = self.road.network.get_lane(
            ("o0", "ir0", 0)
        )

        ego_longitudinal = 94.0

        ego.position = ego_lane.position(
            ego_longitudinal,
            0,
        )

        ego.heading = ego_lane.heading_at(
            ego_longitudinal
        )

        ego.speed = 0.0

        ego.route = [
            ("o0", "ir0", 0),
            ("ir0", "il1", None),
            ("il1", "o1", None),
        ]

        # =====================================================
        # CONSTANT-SPEED TRAFFIC
        # =====================================================

        traffic_speed = 8.0
        traffic_start = 75.0

        # LEFT -> RIGHT
        left_lane = self.road.network.get_lane(
            ("o1", "ir1", 0)
        )

        left_car = Vehicle(
            road=self.road,
            position=left_lane.position(
                traffic_start,
                0,
            ),
            heading=left_lane.heading_at(
                traffic_start
            ),
            speed=traffic_speed,
        )

        left_car.route = [
            ("o1", "ir1", 0),
            ("ir1", "il3", None),
            ("il3", "o3", None),
        ]

        # RIGHT -> LEFT
        right_lane = self.road.network.get_lane(
            ("o3", "ir3", 0)
        )

        right_car = Vehicle(
            road=self.road,
            position=right_lane.position(
                traffic_start,
                0,
            ),
            heading=right_lane.heading_at(
                traffic_start
            ),
            speed=traffic_speed,
        )

        right_car.route = [
            ("o3", "ir3", 0),
            ("ir3", "il1", None),
            ("il1", "o1", None),
        ]

        self.road.vehicles.append(left_car)
        self.road.vehicles.append(right_car)

        self.left_traffic = left_car
        self.right_traffic = right_car

        # =====================================================
        # PARKED VEHICLES
        # =====================================================

        parked_positions = [
            # Upper row - left side
            [-50.0, 7.0],
            [-40.0, 7.0],
            [-30.0, 7.0],
            [-20.0, 7.0],
            [-11.0, 7.0],

            # Upper row - right side
            [11.0, 7.0],
            [20.0, 7.0],
            [30.0, 7.0],
            [40.0, 7.0],
            [50.0, 7.0],

            # Lower row - left side
            [-50.0, -7.0],
            [-40.0, -7.0],
            [-30.0, -7.0],
            [-20.0, -7.0],
            [-11.0, -7.0],

            # Lower row - right side
            [11.0, -7.0],
            [20.0, -7.0],
            [30.0, -7.0],
            [40.0, -7.0],
            [50.0, -7.0],
        ]

        for position in parked_positions:
            parked_car = Vehicle(
                road=self.road,
                position=np.array(
                    position,
                    dtype=float,
                ),
                heading=0.0,
                speed=0.0,
            )

            parked_car.route = None
            parked_car.is_parked = True

            self.road.vehicles.append(
                parked_car
            )

    # =========================================================
    # KEEP PARKED VEHICLES
    # =========================================================

    def _clear_vehicles(self):
        parked_vehicles = [
            vehicle
            for vehicle in self.road.vehicles
            if getattr(
                vehicle,
                "is_parked",
                False,
            )
        ]

        self.road.vehicles = [
            vehicle
            for vehicle in self.road.vehicles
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

    # =========================================================
    # VISIBILITY
    # =========================================================

    def is_traffic_visible(
        self,
        vehicle,
    ):
        x = vehicle.position[0]

        if vehicle is self.left_traffic:
            return -11.0 <= x <= 11.0

        if vehicle is self.right_traffic:
            return -11.0 <= x <= 11.0

        return False

    def get_visible_traffic(self):
        visible = []

        for vehicle in (
            self.left_traffic,
            self.right_traffic,
        ):
            if self.is_traffic_visible(
                vehicle
            ):
                visible.append(vehicle)

        return visible

    # =========================================================
    # LOCAL OBSERVATION
    # =========================================================

    def observe_local(self):
        """
        [
            ego_speed,

            left_visible,
            left_x,
            left_speed,

            right_visible,
            right_x,
            right_speed,
        ]
        """

        ego = self.controlled_vehicles[0]

        observation = np.zeros(
            7,
            dtype=np.float32,
        )

        observation[0] = ego.speed

        # LEFT TRAFFIC
        if self.is_traffic_visible(
            self.left_traffic
        ):
            observation[1] = 1.0
            observation[2] = (
                self.left_traffic.position[0]
            )
            observation[3] = (
                self.left_traffic.speed
            )

        # RIGHT TRAFFIC
        if self.is_traffic_visible(
            self.right_traffic
        ):
            observation[4] = 1.0
            observation[5] = (
                self.right_traffic.position[0]
            )
            observation[6] = (
                self.right_traffic.speed
            )

        return observation