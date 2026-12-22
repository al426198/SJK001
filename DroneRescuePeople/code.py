import os
import math
import cv2
import numpy as np
import HAL
import WebGUI
import Frequency

# GPS coords (given by the tutorial) using latitude-longitude
BOAT_GPS = (40, 16, 48.2, 'N', 3, 49, 3.5, 'W')
SURVIVORS_GPS = (40, 16, 47.23, 'N', 3, 49, 1.78, 'W')

# hyperparameters
TRANSIT_ALTITUDE = 4.0      # travel height (m)
SEARCH_ALTITUDE = 2.5       # search height (m)

SPIRAL_SPACING = 1.5        # radial distance between spiral laps (m)
SPIRAL_ARC_STEP = 0.45      # waypoint distance (m)
MAX_SEARCH_RADIUS = 16.0    # maximum lookup radius (m)
WAYPOINT_TOL = 0.35         # arrival tolerance (m)

ROTATION_STEP = 30          # degrees between rotations
CLUSTER_RADIUS = 1.5        # max cluster radius (m)
MIN_CONFIRMATIONS = 5       # frames needed to confirm a survivor

USE_SKIN_FILTER = True      # with/without skin filter
SKIN_MIN_RATIO = 0.15       # min fraction of skin-like pixels in the ROI
SKIN_CR = (133, 180)        # upper "skin" bound
SKIN_CB = (77, 135)         # lower "skin" bound
FOCAL_FACTOR = 0.75         # focal factor of the camera

# load classifier
CASCADE_CANDIDATES = [
    "/resources/exercises/rescue_people/haarcascade_frontalface_default.xml",
    "/resources/haarcascade_frontalface_default.xml",
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml",
]
face_cascade = cv2.CascadeClassifier()
for path in CASCADE_CANDIDATES:
    if os.path.exists(path) and face_cascade.load(path):
        print(f"Cascade loaded from: {path}")
        break
if face_cascade.empty():
    raise RuntimeError("Could not load haarcascade_frontalface_default.xml")

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# degrees-minutes-seconds to degrees
def dms_to_dd(deg, minutes, seconds, direction):
    dd = deg + minutes / 60.0 + seconds / 3600.0
    return -dd if direction in ('S', 'W') else dd


# latitude-longitude to UTM (meters)
def latlon_to_utm(lat, lon):
    a = 6378137.0
    f = 1.0 / 298.257223563
    k0 = 0.9996
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)

    zone = int((lon + 180.0) / 6.0) + 1
    lon0 = math.radians((zone - 1) * 6.0 - 180.0 + 3.0)

    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)

    N = a / math.sqrt(1.0 - e2 * math.sin(lat_rad) ** 2)
    T = math.tan(lat_rad) ** 2
    C = ep2 * math.cos(lat_rad) ** 2
    A = math.cos(lat_rad) * (lon_rad - lon0)

    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2 ** 2 / 64.0 - 5.0 * e2 ** 3 / 256.0) * lat_rad
        - (3.0 * e2 / 8.0 + 3.0 * e2 ** 2 / 32.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(2.0 * lat_rad)
        + (15.0 * e2 ** 2 / 256.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(4.0 * lat_rad)
        - (35.0 * e2 ** 3 / 3072.0) * math.sin(6.0 * lat_rad)
    )

    easting = k0 * N * (
        A + (1.0 - T + C) * A ** 3 / 6.0
        + (5.0 - 18.0 * T + T ** 2 + 72.0 * C - 58.0 * ep2) * A ** 5 / 120.0
    ) + 500000.0

    northing = k0 * (
        M + N * math.tan(lat_rad) * (
            A ** 2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C ** 2) * A ** 4 / 24.0
            + (61.0 - 58.0 * T + T ** 2 + 600.0 * C - 330.0 * ep2) * A ** 6 / 720.0
        )
    )
    if lat < 0:
        northing += 10000000.0

    return easting, northing


# turns dms to local drone offsets (origin = boat / takeoff point)
def compute_local_target():
    boat_lat = dms_to_dd(*BOAT_GPS[:4])
    boat_lon = dms_to_dd(*BOAT_GPS[4:])
    surv_lat = dms_to_dd(*SURVIVORS_GPS[:4])
    surv_lon = dms_to_dd(*SURVIVORS_GPS[4:])

    boat_e, boat_n = latlon_to_utm(boat_lat, boat_lon)
    surv_e, surv_n = latlon_to_utm(surv_lat, surv_lon)

    return boat_n - surv_n, boat_e - surv_e 


# generate linear waypoints
def generate_line_waypoints(x0, y0, x1, y1, z, step=2.5):
    dist = math.hypot(x1 - x0, y1 - y0)
    num_steps = max(1, int(math.ceil(dist / step)))
    waypoints = []
    for i in range(1, num_steps + 1):
        t = i / float(num_steps)
        waypoints.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0), z))
    return waypoints


# generate spiral waypoints
def generate_spiral_waypoints(cx, cy, z, spacing, arc_step, max_radius):
    b = spacing / (2.0 * math.pi)
    theta = 0.0
    waypoints = [(cx, cy, z)]

    while True:
        r = b * theta
        if r > max_radius:
            break
        d_theta = arc_step / math.sqrt(r ** 2 + b ** 2)
        theta += d_theta
        wx = cx + (b * theta) * math.cos(theta)
        wy = cy + (b * theta) * math.sin(theta)
        waypoints.append((wx, wy, z))

    return waypoints


# rotate image keeping the whole content
def rotate_image_full(gray_img, angle_deg):
    h, w = gray_img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
    new_w = int(h * sin_a + w * cos_a)
    new_h = int(h * cos_a + w * sin_a)
    M[0, 2] += (new_w / 2.0) - cx
    M[1, 2] += (new_h / 2.0) - cy
    rotated = cv2.warpAffine(
        gray_img, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )
    M_inv = cv2.invertAffineTransform(M)
    return rotated, M_inv


# skin-tone check (YCrCb), separates water from skin
def is_skin_patch(bgr_roi):
    if bgr_roi is None or bgr_roi.size == 0:
        return False
    if not USE_SKIN_FILTER:
        return True

    ycrcb = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    mask = (cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1]) & (cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1])
    ratio = np.count_nonzero(mask) / float(mask.size)
    return ratio >= SKIN_MIN_RATIO


# merge detections of the same face found at different rotations
def merge_detections(dets):
    merged = []
    for (cx, cy, r) in dets:
        for item in merged:
            if math.hypot(cx - item[0], cy - item[1]) < max(25.0, 0.8 * max(r, item[2])):
                n = item[3]
                item[0] = (item[0] * n + cx) / (n + 1)
                item[1] = (item[1] * n + cy) / (n + 1)
                item[2] = max(item[2], r)
                item[3] = n + 1
                break
        else:
            merged.append([cx, cy, r, 1])
    return [(c[0], c[1], c[2]) for c in merged]


# multi-angle face detection
# returns (accepted, rejected_by_color_filter)
def detect_faces_multirotation(bgr_img):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    gray = clahe.apply(gray)   
    h, w = gray.shape[:2]

    accepted, rejected = [], []

    for angle in range(0, 360, ROTATION_STEP):
        if angle == 0:
            rot_img, M_inv = gray, None
        else:
            rot_img, M_inv = rotate_image_full(gray, angle)

        faces = face_cascade.detectMultiScale(
            rot_img,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(20, 20),
            maxSize=(110, 110)
        )

        for (fx, fy, fw, fh) in faces:
            cx_rot = fx + fw / 2.0
            cy_rot = fy + fh / 2.0

            if M_inv is not None:
                pt = np.array([[[cx_rot, cy_rot]]], dtype=np.float32)
                cx_orig, cy_orig = cv2.transform(pt, M_inv)[0][0]
            else:
                cx_orig, cy_orig = cx_rot, cy_rot

            half = int(max(fw, fh) / 2.0)
            x1 = max(0, int(cx_orig - half))
            y1 = max(0, int(cy_orig - half))
            x2 = min(w, int(cx_orig + half))
            y2 = min(h, int(cy_orig + half))

            if x2 > x1 and y2 > y1:
                roi_bgr = bgr_img[y1:y2, x1:x2]
                det = (float(cx_orig), float(cy_orig), half)
                if is_skin_patch(roi_bgr):
                    accepted.append(det)
                else:
                    rejected.append(det)

    return merge_detections(accepted), merge_detections(rejected)


# cast 2D image to world coords (ventral camera, yaw-aware)
def pixel_to_world(u, v, img_w, img_h, drone_pos, drone_yaw):
    x_d, y_d, z_d = drone_pos
    focal_px = FOCAL_FACTOR * img_w

    dx_body = z_d * ((img_h / 2.0 - v) / focal_px)
    dy_body = z_d * ((img_w / 2.0 - u) / focal_px)

    x_w = x_d + dx_body * math.cos(drone_yaw) - dy_body * math.sin(drone_yaw)
    y_w = y_d + dx_body * math.sin(drone_yaw) + dy_body * math.cos(drone_yaw)
    return x_w, y_w


# register a person (clustering avoids duplicated detections)
def register_person(xw, yw, clusters):
    for c in clusters:
        if math.hypot(xw - c["x"], yw - c["y"]) < CLUSTER_RADIUS:
            n = c["hits"]
            c["x"] = (c["x"] * n + xw) / (n + 1)
            c["y"] = (c["y"] * n + yw) / (n + 1)
            c["hits"] = n + 1
            return
    clusters.append({"x": xw, "y": yw, "hits": 1})


# compute target
target_x, target_y = compute_local_target()
print(f"Searching at -> x: {target_x:.2f} m, y: {target_y:.2f} m")

# liftoff
HAL.takeoff(TRANSIT_ALTITUDE)
while True:
    pos = HAL.get_position()
    if pos is not None and abs(pos[2] - TRANSIT_ALTITUDE) < 0.3:
        break
    Frequency.tick()

# machine state
state = "GO_TO_ZONE"

# waypoints
transit_wps = generate_line_waypoints(0.0, 0.0, target_x, target_y, TRANSIT_ALTITUDE, step=2.5)
spiral_wps = generate_spiral_waypoints(
    target_x, target_y, SEARCH_ALTITUDE,
    SPIRAL_SPACING, SPIRAL_ARC_STEP, MAX_SEARCH_RADIUS
)
return_wps = list(reversed(transit_wps)) + [(0.0, 0.0, TRANSIT_ALTITUDE)]
wp_idx = 0
person_clusters = []

while True:
    pos = HAL.get_position()
    yaw = HAL.get_yaw()
    ventral_img = HAL.get_ventral_image()
    frontal_img = HAL.get_frontal_image()

    if pos is None:
        Frequency.tick()
        continue

    # movement state machine
    if state == "GO_TO_ZONE":
        wx, wy, wz = transit_wps[wp_idx]
        HAL.set_cmd_pos(wx, wy, wz, 0.0)
        if math.hypot(pos[0] - wx, pos[1] - wy) < WAYPOINT_TOL:
            wp_idx += 1
            if wp_idx >= len(transit_wps):
                print("Target reached")
                state = "SEARCH"
                wp_idx = 0

    elif state == "SEARCH":
        wx, wy, wz = spiral_wps[wp_idx]
        HAL.set_cmd_pos(wx, wy, wz, 0.0)
        if math.hypot(pos[0] - wx, pos[1] - wy) < WAYPOINT_TOL and abs(pos[2] - wz) < 0.3:
            wp_idx += 1
            if wp_idx >= len(spiral_wps):
                print("Finished spiral movement")
                state = "RETURN_TO_BOAT"
                wp_idx = 0

    elif state == "RETURN_TO_BOAT":
        wx, wy, wz = return_wps[wp_idx]
        HAL.set_cmd_pos(wx, wy, wz, 0.0)
        if math.hypot(pos[0] - wx, pos[1] - wy) < WAYPOINT_TOL:
            wp_idx += 1
            if wp_idx >= len(return_wps):
                state = "LAND"

    elif state == "LAND":
        HAL.land()
        confirmed = [c for c in person_clusters if c["hits"] >= MIN_CONFIRMATIONS]
        print("\n================ SUMMARY ================")
        print(f"Detected: {len(confirmed)}")
        for idx, p in enumerate(confirmed, start=1):
            print(f"Survivor #{idx} at: x = {p['x']:.2f} m, y = {p['y']:.2f} m")
        print("====================================================\n")
        break

    # vision module
    if ventral_img is not None and ventral_img.size > 0:
        debug_img = ventral_img.copy()
        img_h, img_w = debug_img.shape[:2]

        # detect faces while on the spiral
        if state == "SEARCH":
            detections, rejected = detect_faces_multirotation(ventral_img)

            # red = false positive (skin filter rejected)
            for (cx, cy, r) in rejected:
                cv2.circle(debug_img, (int(cx), int(cy)), int(r), (0, 0, 255), 1)

            # green = accepted
            for (cx, cy, r) in detections:
                cv2.circle(debug_img, (int(cx), int(cy)), int(r), (0, 255, 0), 2)
                xw, yw = pixel_to_world(cx, cy, img_w, img_h, pos, yaw)
                register_person(xw, yw, person_clusters)

        confirmed_count = sum(1 for c in person_clusters if c["hits"] >= MIN_CONFIRMATIONS)
        cv2.putText(
            debug_img,
            f"State: {state}, found: {confirmed_count}",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
        WebGUI.showImage(debug_img)

    if frontal_img is not None and frontal_img.size > 0:
        WebGUI.showLeftImage(frontal_img)

    Frequency.tick()
