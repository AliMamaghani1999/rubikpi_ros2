import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from tf2_msgs.msg import TFMessage
import numpy as np
import threading
import csv, math, os, random, re, time

# HW5: "roomba" coverage of the arena inside virtual boundaries, with behaviors in priority order
# (subsumption style). Localization is the HW2/HW4 EKF on the known tag map.
HW5 = os.path.expanduser('~/HW5')
LOG_DIR = os.path.join(HW5, 'logs')


def load_tags():
    """tag map ~/HW5/map.txt: frame name -> world x (m), y (m), direction the tag faces (rad)"""
    tags = {}
    with open(os.path.join(HW5, 'map.txt')) as f:
        for line in f:
            if line.strip() and not line.startswith('#'):
                k, x, y, th = line.split(',')
                tags[f'tag_{int(k)}'] = (float(x), float(y), float(th))
    return tags


TAGS = load_tags()
CAMERA_FORWARD = 0.09   # m the camera sits ahead of the robot center

# Motor commands, same values as the W and A/D keys in keyboard_control.py
DRIVE_L, DRIVE_R = 0.3, 0.25    # W: forward
TURN_SPEED = 0.3                # A/D: spin in place (L=-0.3,R=0.3 is left)

# CALIBRATE THESE on the floor: they carry the estimate when no tag is visible
LINEAR_SPEED = 0.40         # m/s the robot actually moves with DRIVE_L/DRIVE_R
ANGULAR_SPEED_LEFT = 1.65   # rad/s the robot actually spins LEFT with TURN_SPEED (measured in HW2/HW3)
ANGULAR_SPEED_RIGHT = 1.72  # rad/s the robot actually spins RIGHT with TURN_SPEED

# Controller
POS_TOL = 0.03                  # m: close enough to a waypoint
ANGLE_TOL = math.radians(3)     # rad: close enough to a heading
MAX_HEADING_ERROR = math.radians(25)    # stop driving and turn if further off
HEADING_GAIN = 0.4              # steering command per rad of heading error
LINE_GAIN = 2.0                 # how hard to aim back at the line, per m off it
MAX_STEER = 0.10                # largest steering command
SLOW_DIST = 0.50                # m from the waypoint where the robot slows down
MIN_SPEED_FACTOR = 0.5          # slowest fraction of DRIVE_L/DRIVE_R
MIN_PULSE = 0.06                # s: shortest spin the motors respond to
MAX_TURN_TRIES = 8              # spin + look attempts per turn
REFINE_TOL = 0.05               # m: if a stop is further off than this, creep closer
REFINE_TRIES = 2                # creep attempts per waypoint
CREEP_TIMEOUT = 3.0             # s: longest single creep
PAUSE = 0.7                     # s to stop between moves so tags can be read
SPIN_SETTLE = 0.3               # s after a spin before tag readings are trusted
SPIN_UNCERTAINTY = 0.25         # a timed spin can be off by this fraction of its angle
FRESH_TAG_WAIT = 1.5            # s to wait for a usable tag reading after a spin

# When no tag is visible
TAG_TIMEOUT = 2.0               # s without a tag before the robot stops to look
SEARCH_PULSE = 0.15             # s of each search spin
# search spins before giving up: one full circle (pulses are a bit longer than the motors' dead time, so
# this slightly overestimates the angle of each pulse; the extra pulses make sure the circle is complete)
SEARCH_TRIES = math.ceil(2 * math.pi / (SEARCH_PULSE * ANGULAR_SPEED_LEFT)) + 2

# How unsure the motor-command estimate gets while driving, after 1 m
DRIVE_POS_STD = 0.05            # m
DRIVE_ANGLE_STD = 0.12          # rad

# Measurement noise of a tag reading (range, bearing, tag direction)
RANGE_STD = 0.01
RANGE_STD_PER_M = 0.015
BEARING_STD = 0.02
TAG_ANGLE_STD = 0.05
TAG_ANGLE_STD_PER_M = 0.10
# Coverage
ARENA = 8 * 0.3048          # m, square arena side
ROBOT_RADIUS = 0.15         # m, half the robot diagonal
MARGIN = 0.10               # m, extra room for localization error (5 cm let the robot reach a wall)
COVER_WIDTH = 0.20          # m, width of the strip the robot sweeps (its body width)
LANE_SPACING = 0.15         # m, lanes closer than COVER_WIDTH so they overlap (see the coverage guarantee)
BOUNDARY_TOL = 0.08         # m the estimate may stray outside the allowed area before the boundary behavior acts
                            # (robot center still >= 17 cm from a wall, more than its 15 cm radius)
BOUNCE_SPREAD = math.radians(60)    # bounce: new heading within this angle of the inward normal

TAG_DELAY = 0.25    # s a tag reading is old by the time it arrives
GATE = 16.3     # chi-square, 3 degrees of freedom, p = 0.001
MAX_REJECTS = 10    # consecutive rejected readings before trusting the estimate less
REJECT_POS_STD = 0.15                   # m of uncertainty added after that
REJECT_ANGLE_STD = math.radians(10)     # rad of uncertainty added after that


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class CoverageControllerNode(Node):
    def __init__(self):
        super().__init__('coverage_controller_node')

        # localize_only: estimate the pose from tags, never move the motors
        self.localize_only = self.declare_parameter('localize_only', False).value
        # mode: lawnmower (back-and-forth lanes) or bounce (straight until a virtual wall, then a random turn)
        self.mode = self.declare_parameter('mode', 'lawnmower').value
        # bounce runs until this many seconds have passed
        self.time_limit = self.declare_parameter('time_limit', 300.0).value
        random.seed(self.declare_parameter('seed', 1).value)
        # start_auto: take the start pose from the first tag readings (no need to place the robot);
        # otherwise start from start_x, start_y, start_theta (m, rad), by default 7 ft, 1 ft, facing +y
        self.start_auto = self.declare_parameter('start_auto', True).value
        self.start_pose = (self.declare_parameter('start_x', 7 * 0.3048).value,
                           self.declare_parameter('start_y', 1 * 0.3048).value,
                           self.declare_parameter('start_theta', math.pi / 2).value)
        # allowed area for the robot center: the arena with the walls moved in by robot radius + margin
        self.lo = ROBOT_RADIUS + MARGIN
        self.hi = ARENA - ROBOT_RADIUS - MARGIN
        self.path_name = self.mode

        # create publisher for motor commands
        self.publisher = self.create_publisher(
            Float32MultiArray,
            'motor_commands',
            10
        )

        # motor state
        self.current_L = 0.0
        self.current_R = 0.0
        self.running = True

        # pose estimate: x, y, theta and its covariance
        self.lock = threading.Lock()
        self.state = np.zeros(3)
        self.cov = np.diag([0.02**2, 0.02**2, math.radians(3)**2])
        self.initialized = False
        self.rejects = 0
        self.total_rejects = 0
        self.speed = 0.0
        self.turn_rate = 0.0
        self.ignore_until = 0.0
        self.last_accept_time = 0.0
        self.last_tag_time = 0.0
        self.last_tag = ''
        self.last_predict = time.monotonic()
        self.tick = 0

        if not self.localize_only and not self.start_auto:
            self.state = np.array(self.start_pose)
            self.initialized = True
        elif not self.localize_only:
            # very unsure until the tags have been read: the readings during the start look settle it
            self.cov = np.diag([0.3**2, 0.3**2, math.radians(30)**2])

        # log the pose for the trajectory plot
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        stamp = f'{self.path_name if not self.localize_only else "localize"}_{stamp}'
        self.pose_file = open(os.path.join(LOG_DIR, f'pose_{stamp}.csv'), 'w', newline='')
        self.pose_log = csv.writer(self.pose_file)
        self.pose_log.writerow(['t', 'x', 'y', 'theta', 'L', 'R', 'last_tag', 'tag_age'])
        self.waypoint_file = open(os.path.join(LOG_DIR, f'waypoints_{stamp}.csv'), 'w', newline='')
        self.waypoint_log = csv.writer(self.waypoint_file)
        self.waypoint_log.writerow(['i', 'goal_x', 'goal_y', 'goal_theta', 'x', 'y', 'theta', 'err_m', 'err_rad'])
        # which behavior is in control, for the control-flow illustration
        self.behavior_file = open(os.path.join(LOG_DIR, f'behaviors_{stamp}.csv'), 'w', newline='')
        self.behavior_log = csv.writer(self.behavior_file)
        self.behavior_log.writerow(['t', 'behavior', 'event', 'x', 'y', 'theta'])
        self.start_time = time.monotonic()

        self.subscription = self.create_subscription(TFMessage, '/tf', self.on_tf, 50)

        # setup timer to publish commands at 20Hz
        self.timer = self.create_timer(0.05, self.publish_motor_commands)  # 20Hz

        self.get_logger().info(f'Coverage Controller Node started, mode {self.mode}')

        # run the behaviors in a separate thread (timer keeps publishing)
        if not self.localize_only:
            self.behavior_thread = threading.Thread(target=self.run_behaviors, daemon=True)
            self.behavior_thread.start()

    # ---- pose estimate ----

    def on_tf(self, msg):
        """correct the pose estimate with every tag the camera sees"""
        for t in msg.transforms:
            # the detector names tags tag_N or 36h11:N depending on its config
            m = re.search(r'(\d+)$', t.child_frame_id)
            name = f'tag_{int(m.group(1))}' if m else ''
            if name not in TAGS:
                continue
            p = t.transform.translation
            q = t.transform.rotation
            # tag +z points out of its face: third column of the rotation matrix
            nx = 2 * (q.x * q.z + q.w * q.y)
            nz = 1 - 2 * (q.x * q.x + q.y * q.y)
            # camera: x right, z forward. robot: x forward, y left.
            rng = math.hypot(p.x, p.z)
            bearing = math.atan2(-p.x, p.z)
            tag_angle = math.atan2(-nx, nz)
            with self.lock:
                # a reading taken mid-spin is too old to match the current heading
                spinning = self.current_L * self.current_R < 0
                if not spinning and time.monotonic() >= self.ignore_until:
                    self.correct(TAGS[name], rng, bearing, tag_angle)
                self.last_tag_time = time.monotonic()
                self.last_tag = name

    def pose_from_tag(self, tag, rng, bearing, tag_angle):
        """the robot pose one tag reading implies by itself"""
        theta = wrap(tag[2] - tag_angle)
        cam_x = tag[0] - rng * math.cos(theta + bearing)
        cam_y = tag[1] - rng * math.sin(theta + bearing)
        return np.array([cam_x - CAMERA_FORWARD * math.cos(theta),
                         cam_y - CAMERA_FORWARD * math.sin(theta), theta])

    def correct(self, tag, rng, bearing, tag_angle):
        """extended Kalman filter update from one tag reading"""
        if not self.initialized:
            self.state = self.pose_from_tag(tag, rng, bearing, tag_angle)
            self.initialized = True
            return

        x, y, theta = self.state
        s, c = math.sin(theta), math.cos(theta)
        dx = tag[0] - (x + CAMERA_FORWARD * c)
        dy = tag[1] - (y + CAMERA_FORWARD * s)
        r2 = max(dx * dx + dy * dy, 1e-6)
        r = math.sqrt(r2)

        innovation = np.array([rng - r,
                               wrap(bearing - (math.atan2(dy, dx) - theta)),
                               wrap(tag_angle - (tag[2] - theta))])
        f = CAMERA_FORWARD
        H = np.array([
            [-dx / r, -dy / r, (dx * f * s - dy * f * c) / r],
            [dy / r2, -dx / r2, (-dy * f * s - dx * f * c) / r2 - 1.0],
            [0.0, 0.0, -1.0],
        ])
        # a far tag gives good bearing but poor direction, so trust it less
        # while moving, the delay adds range error too
        R = np.diag([(RANGE_STD + RANGE_STD_PER_M * r)**2 + (self.speed * TAG_DELAY)**2,
                     BEARING_STD**2 + (self.turn_rate * TAG_DELAY)**2,
                     (TAG_ANGLE_STD + TAG_ANGLE_STD_PER_M * r)**2])
        S = H @ self.cov @ H.T + R

        # ignore readings that disagree too much with the estimate
        if innovation @ np.linalg.solve(S, innovation) > GATE:
            self.rejects += 1
            self.total_rejects += 1
            if self.rejects >= MAX_REJECTS:
                # let the next readings pull the estimate over instead of jumping it
                self.get_logger().warn('Tag readings keep disagreeing: trusting the estimate less')
                self.cov = self.cov + np.diag([REJECT_POS_STD**2, REJECT_POS_STD**2, REJECT_ANGLE_STD**2])
                self.rejects = 0
            return
        self.rejects = 0
        self.last_accept_time = time.monotonic()

        K = self.cov @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ innovation
        self.state[2] = wrap(self.state[2])
        self.cov = (np.eye(3) - K @ H) @ self.cov

    def predict(self, dt):
        """move the estimate using the current motor commands (no tag needed)"""
        L, R = self.current_L, self.current_R
        if L * R < 0:   # spinning in place
            v = 0.0
            speed = ANGULAR_SPEED_LEFT if R > L else ANGULAR_SPEED_RIGHT
            w = speed * math.copysign(1.0, R - L) * abs(R - L) / (2 * TURN_SPEED)
        else:           # driving: DRIVE_R - DRIVE_L is trim, not steering
            v = LINEAR_SPEED * (L + R) / (DRIVE_L + DRIVE_R)
            w = ANGULAR_SPEED_LEFT * ((R - L) - (DRIVE_R - DRIVE_L) * (L + R) / (DRIVE_L + DRIVE_R)) / (2 * TURN_SPEED)

        with self.lock:
            self.speed = v
            self.turn_rate = w
            theta = self.state[2]
            self.state[0] += v * math.cos(theta) * dt
            self.state[1] += v * math.sin(theta) * dt
            self.state[2] = wrap(theta + w * dt)
            F = np.array([[1.0, 0.0, -v * math.sin(theta) * dt],
                          [0.0, 1.0, v * math.cos(theta) * dt],
                          [0.0, 0.0, 1.0]])
            # uncertainty grows with distance driven, so far tags can correct drift early
            moved = abs(v) * dt
            Q = np.diag([DRIVE_POS_STD**2 * moved + 1e-7,
                         DRIVE_POS_STD**2 * moved + 1e-7,
                         DRIVE_ANGLE_STD**2 * moved + (0.15 * abs(w) * dt)**2 + 1e-7])
            self.cov = F @ self.cov @ F.T + Q

    def pose(self):
        with self.lock:
            return tuple(self.state)

    def tag_age(self):
        with self.lock:
            return time.monotonic() - self.last_tag_time

    # ---- control ----

    def stop(self):
        if self.current_L * self.current_R < 0:
            self.ignore_until = time.monotonic() + SPIN_SETTLE
        self.current_L = 0.0
        self.current_R = 0.0

    def stop_and_look(self):
        """stop so the camera gets sharp images, return True if it sees a tag"""
        self.stop()
        time.sleep(PAUSE)
        return self.tag_age() < PAUSE

    def spin(self, angle):
        """spin toward angle (positive = left) for the time it should take"""
        speed = ANGULAR_SPEED_LEFT if angle > 0 else ANGULAR_SPEED_RIGHT
        direction = 1.0 if angle > 0 else -1.0
        self.current_L = -direction * TURN_SPEED
        self.current_R = direction * TURN_SPEED
        time.sleep(max(abs(angle) / speed, MIN_PULSE))
        self.stop()
        # timing errors add up over a spin, so the next tag reading must be able to fix them
        with self.lock:
            self.cov[2, 2] += (SPIN_UNCERTAINTY * angle)**2

    def wait_for_reading(self, since):
        """wait until a tag reading newer than since has corrected the estimate"""
        end = time.monotonic() + FRESH_TAG_WAIT
        while self.running and time.monotonic() < end:
            if self.last_accept_time > since:
                return True
            time.sleep(0.05)
        return False

    def search_for_tag(self, direction=1.0):
        """spin in small steps until a tag appears, return False if none does.
        direction: 1 = left, -1 = right; after a turn, keep turning the same way"""
        self.get_logger().warn('No tag visible: searching')
        self.log_behavior('localize', 'search')
        for _ in range(SEARCH_TRIES):
            if not self.running:
                return False
            self.current_L = -direction * TURN_SPEED
            self.current_R = direction * TURN_SPEED
            time.sleep(SEARCH_PULSE)
            if self.stop_and_look():
                self.get_logger().info(f'Found {self.last_tag}')
                return True
        self.get_logger().warn('No tag after a full circle: giving up')
        return False

    def turn_to(self, heading):
        """spin to heading, re-reading the tags after each spin"""
        for _ in range(MAX_TURN_TRIES):
            if not self.running:
                return False
            error = wrap(heading - self.pose()[2])
            if abs(error) < ANGLE_TOL:
                return True
            self.spin(error)
            spin_end = time.monotonic() + SPIN_SETTLE
            if self.stop_and_look():
                self.wait_for_reading(spin_end)
                continue
            # no tag at this heading: keep turning the same way until one appears, which fixes the heading
            if not self.search_for_tag(1.0 if error > 0 else -1.0):
                return False
            self.wait_for_reading(time.monotonic())
            # then turn back once on the spin timing alone; looking again would only find nothing again
            error = wrap(heading - self.pose()[2])
            if abs(error) >= ANGLE_TOL:
                self.spin(error)
                self.stop()
                time.sleep(PAUSE)
            self.get_logger().info('No tag at this heading: turned back on spin timing')
            return True
        self.get_logger().warn(f'Heading still off after {MAX_TURN_TRIES} tries')
        return True

    def drive_to(self, goal_x, goal_y, guard=True):
        """drive along the line to a point, correcting with left and right speed.
        Returns False if lost, 'boundary' if the estimate left the allowed area (the boundary behavior takes over).
        guard=False: no boundary check, for the boundary behavior itself driving back inside."""
        start_x, start_y, _ = self.pose()
        leg_x, leg_y = goal_x - start_x, goal_y - start_y
        leg_heading = math.atan2(leg_y, leg_x)
        leg_length = max(math.hypot(leg_x, leg_y), 1e-6)
        while self.running:
            x, y, theta = self.pose()
            dx, dy = goal_x - x, goal_y - y
            distance = math.hypot(dx, dy)
            # reached it, or went past it along the leg
            if distance < POS_TOL or dx * leg_x + dy * leg_y < 0:
                break
            # virtual wall: a higher behavior than driving
            if guard and self.outside(x, y):
                self.stop()
                return 'boundary'

            # no tag for too long: stop and look before going on
            if self.tag_age() > TAG_TIMEOUT:
                if not self.stop_and_look() and not self.search_for_tag():
                    return False
                continue

            # how far left of the line the robot is, and the heading that returns to it
            off_line = (leg_x * (y - start_y) - leg_y * (x - start_x)) / leg_length
            error = wrap(leg_heading - math.atan(LINE_GAIN * off_line) - theta)
            if abs(error) > MAX_HEADING_ERROR and distance > SLOW_DIST:
                self.stop()
                if not self.turn_to(math.atan2(dy, dx)):
                    return False
                continue

            steer = max(-MAX_STEER, min(MAX_STEER, HEADING_GAIN * error))
            factor = max(MIN_SPEED_FACTOR, min(1.0, distance / SLOW_DIST))
            self.current_L = max(0.0, DRIVE_L * factor - steer)
            self.current_R = max(0.0, DRIVE_R * factor + steer)
            time.sleep(0.05)
        self.stop()
        return self.running

    def refine_position(self, goal_x, goal_y):
        """after stopping, creep closer if a fresh tag reading says the stop is off"""
        for _ in range(REFINE_TRIES):
            if not self.running:
                return False
            since = time.monotonic()
            self.stop_and_look()
            # without a fresh reading the error is not known well enough to act on
            if not self.wait_for_reading(since):
                self.get_logger().warn('No fresh tag reading, skipping the position correction')
                return True
            x, y, theta = self.pose()
            dx, dy = goal_x - x, goal_y - y
            distance = math.hypot(dx, dy)
            if distance < REFINE_TOL:
                return True
            self.get_logger().info(f'Stopped {distance*100:.1f} cm off, correcting')

            # overshot: back up instead of spinning around next to the tag
            bearing = math.atan2(dy, dx)
            backward = abs(wrap(bearing - theta)) > math.pi / 2
            if not self.turn_to(wrap(bearing + math.pi) if backward else bearing):
                return False
            sign = -1.0 if backward else 1.0
            end = time.monotonic() + CREEP_TIMEOUT
            while self.running and time.monotonic() < end:
                x, y, _ = self.pose()
                dx, dy = goal_x - x, goal_y - y
                # reached it, or went past it
                if math.hypot(dx, dy) < POS_TOL or dx * math.cos(bearing) + dy * math.sin(bearing) < 0:
                    break
                self.current_L = sign * DRIVE_L * MIN_SPEED_FACTOR
                self.current_R = sign * DRIVE_R * MIN_SPEED_FACTOR
                time.sleep(0.05)
            self.stop()
        return True

    def record_waypoint(self, i, goal):
        x, y, theta = self.pose()
        err_m = math.hypot(goal[0] - x, goal[1] - y)
        err_rad = wrap(goal[2] - theta)
        self.waypoint_log.writerow([i, goal[0], goal[1], goal[2], x, y, theta, err_m, err_rad])
        self.waypoint_file.flush()
        self.get_logger().info(f'Waypoint {i} done: estimate x={x:.3f} y={y:.3f} '
                               f'angle={theta:.3f}, error {err_m*100:.1f} cm, {math.degrees(err_rad):.1f} deg')

    # ---- behaviors ----

    def log_behavior(self, behavior, event):
        x, y, theta = self.pose()
        self.behavior_log.writerow([round(time.monotonic() - self.start_time, 3), behavior, event,
                                    round(x, 4), round(y, 4), round(theta, 4)])
        self.behavior_file.flush()

    def outside(self, x, y):
        """the estimate is past a virtual wall by more than the tolerance"""
        return min(x - self.lo, self.hi - x, y - self.lo, self.hi - y) < -BOUNDARY_TOL

    def inward_normal(self, x, y):
        """direction pointing away from the nearest virtual wall(s); at a corner, away from both"""
        nx = (1.0 if x - self.lo < 0.10 else 0.0) - (1.0 if self.hi - x < 0.10 else 0.0)
        ny = (1.0 if y - self.lo < 0.10 else 0.0) - (1.0 if self.hi - y < 0.10 else 0.0)
        if nx == 0 and ny == 0:
            # not near a wall: point to the center
            nx, ny = ARENA / 2 - x, ARENA / 2 - y
        return math.atan2(ny, nx)

    def boundary_hit(self, x, y, heading):
        """where a straight drive from (x, y) along heading meets the allowed area's edge"""
        c, s = math.cos(heading), math.sin(heading)
        t = math.inf
        for d, p in ((c, x), (s, y)):
            if d > 1e-9:
                t = min(t, (self.hi - p) / d)
            elif d < -1e-9:
                t = min(t, (self.lo - p) / d)
        t = max(t, 0.0)
        return x + t * c, y + t * s

    def lanes(self):
        """lawnmower: lanes along x, LANE_SPACING apart (or a little less, to end exactly on the far edge),
        starting with the lane end nearest the start pose"""
        n = math.ceil((self.hi - self.lo) / LANE_SPACING) + 1
        ys = np.linspace(self.lo, self.hi, n)
        sx, sy, _ = self.start_pose
        if abs(sy - self.lo) > abs(sy - self.hi):
            ys = ys[::-1]
        x0, x1 = (self.hi, self.lo) if abs(sx - self.hi) < abs(sx - self.lo) else (self.lo, self.hi)
        points = []
        for k, y in enumerate(ys):
            a, b = (x0, x1) if k % 2 == 0 else (x1, x0)
            points += [(a, float(y)), (b, float(y))]
        return points

    def avoid_boundary(self):
        """virtual wall behavior: back inside, toward the interior, to the nearest allowed point"""
        self.log_behavior('boundary', 'outside, returning')
        x, y, _ = self.pose()
        tx = min(max(x, self.lo + 0.05), self.hi - 0.05)
        ty = min(max(y, self.lo + 0.05), self.hi - 0.05)
        if not self.turn_to(math.atan2(ty - y, tx - x)):
            return False
        return self.drive_to(tx, ty, guard=False) is not False

    def go_to(self, gx, gy, refine=True):
        """turn toward a point and drive to it; the boundary behavior takes over if the estimate leaves the area.
        Returns False if lost."""
        x, y, _ = self.pose()
        if math.hypot(gx - x, gy - y) < POS_TOL:
            return True
        if not self.turn_to(math.atan2(gy - y, gx - x)):
            return False
        result = self.drive_to(gx, gy)
        if result == 'boundary':
            return self.avoid_boundary()
        if not result:
            return False
        return self.refine_position(gx, gy) if refine else True

    def run_behaviors(self):
        """Behaviors, highest priority first:
        1. stop: time limit reached or coverage finished
        2. localize: no tag for TAG_TIMEOUT -> stop and search, up to a full circle (inside drive_to / turn_to)
        3. boundary: estimate outside the allowed area -> turn and drive back inside (preempts driving)
        4. cover: lawnmower lanes, or bounce (straight to the virtual wall, then a random heading inward)"""
        time.sleep(1.0)  # give motor_control and the camera time to connect
        self.log_behavior('localize', 'start')
        if not self.stop_and_look() and not self.search_for_tag():
            self.finish('No tag visible at the start, not moving')
            return
        if self.start_auto:
            time.sleep(2.0)     # more readings to settle the start pose
            x, y, theta = self.pose()
            self.start_pose = (x, y, theta)
            sd = math.sqrt(max(self.cov[0, 0], self.cov[1, 1]))
            self.get_logger().info(f'Start pose from tags: x={x:.3f} y={y:.3f} angle={math.degrees(theta):.1f} deg, '
                                   f'std {sd * 100:.1f} cm')
            if self.outside(x, y):
                self.log_behavior('boundary', 'start outside, returning')
                if not self.avoid_boundary():
                    self.finish('Lost returning inside')
                    return

        if self.mode == 'lawnmower':
            points = self.lanes()
            self.get_logger().info(f'Lawnmower: {len(points) // 2} lanes, {LANE_SPACING * 100:.0f} cm apart')
            i = 0
            while self.running and i < len(points):
                if time.monotonic() - self.start_time > self.time_limit:
                    self.finish('Time limit reached')
                    return
                gx, gy = points[i]
                self.log_behavior('cover', f'lane {i // 2} {"start" if i % 2 == 0 else "end"}')
                self.get_logger().info(f'Lane {i // 2}, point {i}: x={gx:.3f}, y={gy:.3f}')
                if not self.go_to(gx, gy):
                    self.finish(f'Lost on the way to point {i}')
                    return
                x, y, _ = self.pose()
                # back on the point (not just back inside after a boundary event): go on to the next one
                if math.hypot(gx - x, gy - y) < 0.08:
                    self.record_waypoint(i, (gx, gy, 0.0))
                    i += 1
            self.finish('All lanes covered')
            return

        # bounce
        heading = self.pose()[2]
        bounces = 0
        while self.running:
            if time.monotonic() - self.start_time > self.time_limit:
                self.finish(f'Time limit reached after {bounces} bounces')
                return
            x, y, _ = self.pose()
            gx, gy = self.boundary_hit(x, y, heading)
            self.log_behavior('cover', f'straight, heading {math.degrees(heading):.0f}')
            if not self.go_to(gx, gy, refine=False):
                self.finish('Lost while bouncing')
                return
            # at the virtual wall: new random heading pointing inside
            x, y, _ = self.pose()
            heading = wrap(self.inward_normal(x, y) + random.uniform(-BOUNCE_SPREAD, BOUNCE_SPREAD))
            bounces += 1
            self.log_behavior('boundary', f'bounce {bounces}, new heading {math.degrees(heading):.0f}')

    def finish(self, reason):
        self.stop()
        self.get_logger().info(f'{reason}, {self.total_rejects} tag readings rejected, shutting down...')
        self.running = False
        rclpy.shutdown()

    def publish_motor_commands(self):
        """Publish motor commands to ROS topic"""
        if self.running and rclpy.ok():
            try:
                now = time.monotonic()
                self.predict(now - self.last_predict)
                self.last_predict = now

                msg = Float32MultiArray()
                msg.data = [float(self.current_L), float(self.current_R)]
                self.publisher.publish(msg)

                # 2Hz: log the pose for the trajectory plot
                self.tick += 1
                if self.tick % 10 == 0:
                    x, y, theta = self.pose()
                    age = self.tag_age()
                    self.pose_log.writerow([round(now - self.start_time, 3), x, y, theta,
                                            self.current_L, self.current_R, self.last_tag, round(age, 3)])
                    self.pose_file.flush()
                    if self.localize_only:
                        self.get_logger().info(f'x={x:.3f} y={y:.3f} angle={theta:.3f} '
                                               f'({math.degrees(theta):.1f} deg) {self.last_tag} age={age:.2f}s')
            except Exception as e:
                # Context may be shutting down, ignore errors
                if self.running:
                    self.get_logger().error(f'Error publishing command: {str(e)}')

    def destroy_node(self):
        """Cleanup operations when node is destroyed"""
        self.running = False

        # Send stop command before shutdown
        msg = Float32MultiArray()
        msg.data = [0.0, 0.0]
        self.publisher.publish(msg)
        self.get_logger().info('Stop command sent')

        self.pose_file.close()
        self.waypoint_file.close()
        self.behavior_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CoverageControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass

        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass
        return 0  # <-- ensure exit code 0


if __name__ == '__main__':
    main()
